#include "Frontend/Raising/StructuredRaising.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MD5.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO/SCCP.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace loom::raising {
namespace {

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "exact_call_canonicalization_invalid: " +
                                     message);
}

// Match LLVM GlobalOpt's linkage condition for replacing an alias by its
// aliasee. In particular, a locally bound alias may bypass ELF preemption of
// an aliasee whose own symbol is preemptible.
bool bindsInLinkageUnit(const llvm::GlobalValue &value) {
  return !value.isInterposable() &&
         (value.isDSOLocal() || value.isImplicitDSOLocal());
}

bool matchesCall(const llvm::CallBase &call, const llvm::Function &target) {
  return !target.isDeclaration() &&
         call.getFunctionType() == target.getFunctionType() &&
         call.getCallingConv() == target.getCallingConv() &&
         call.getCalledOperand()->getType() == target.getType();
}

void normalizeDirectAliases(llvm::Module &module) {
  for (llvm::Function &function : module) {
    for (llvm::Instruction &instruction : llvm::instructions(function)) {
      auto *call = llvm::dyn_cast<llvm::CallBase>(&instruction);
      if (!call || !llvm::isa<llvm::CallInst, llvm::InvokeInst>(call))
        continue;
      llvm::Value *operand = call->getCalledOperand();
      if (!llvm::isa<llvm::GlobalAlias>(operand))
        continue;
      llvm::SmallPtrSet<const llvm::GlobalAlias *, 4> visited;
      while (auto *alias = llvm::dyn_cast<llvm::GlobalAlias>(operand)) {
        if (!bindsInLinkageUnit(*alias) ||
            alias->getValueType() != call->getFunctionType() ||
            !visited.insert(alias).second)
          break;
        operand = alias->getAliasee();
      }
      auto *target = llvm::dyn_cast<llvm::Function>(operand);
      if (target && bindsInLinkageUnit(*target) && matchesCall(*call, *target))
        call->setCalledOperand(target);
    }
  }
}

struct CallbackBinding final {
  unsigned argumentOrdinal;
  llvm::Function *target;
};

bool isExactCallbackFormal(const llvm::Argument &argument,
                           const llvm::Function &target) {
  if (argument.use_empty())
    return false;
  for (const llvm::Use &use : argument.uses()) {
    const auto *call = llvm::dyn_cast<llvm::CallBase>(use.getUser());
    if (!call || !llvm::isa<llvm::CallInst, llvm::InvokeInst>(call) ||
        !call->isCallee(&use) || !matchesCall(*call, target))
      return false;
  }
  return true;
}

llvm::SmallVector<CallbackBinding, 2> deriveBindings(llvm::CallBase &call,
                                                     llvm::Function &callee) {
  llvm::SmallVector<CallbackBinding, 2> bindings;
  if (callee.isDeclaration() || callee.isVarArg() || callee.getName().empty() ||
      !bindsInLinkageUnit(callee) || call.getCallingConv() != callee.getCallingConv() ||
      call.arg_size() != callee.arg_size())
    return bindings;

  for (llvm::Argument &argument : callee.args()) {
    llvm::Value *actual = call.getArgOperand(argument.getArgNo());
    auto *target = llvm::dyn_cast<llvm::Function>(actual);
    if (!target || target->isDeclaration() ||
        target->getName().empty() || actual->getType() != argument.getType() ||
        !isExactCallbackFormal(argument, *target))
      continue;
    bindings.push_back(CallbackBinding{argument.getArgNo(), target});
  }
  return bindings;
}

std::string bindingKey(llvm::Function &callee,
                       llvm::ArrayRef<CallbackBinding> bindings) {
  std::string key;
  llvm::raw_string_ostream stream(key);
  stream << callee.getName() << '\0';
  for (const CallbackBinding &binding : bindings)
    stream << binding.argumentOrdinal << ':' << binding.target->getName()
           << '\0';
  return key;
}

std::string specializationName(llvm::StringRef key) {
  llvm::MD5 hash;
  hash.update(key);
  llvm::MD5::MD5Result result;
  hash.final(result);
  llvm::SmallString<32> digest;
  llvm::MD5::stringifyResult(result, digest);
  return (llvm::Twine("__loom_callback_specialization_") + digest).str();
}

void appendCalls(llvm::Function &function,
                 llvm::SmallVectorImpl<llvm::CallBase *> &worklist) {
  for (llvm::Instruction &instruction : llvm::instructions(function))
    if (auto *call = llvm::dyn_cast<llvm::CallBase>(&instruction);
        call && !call->isInlineAsm())
      worklist.push_back(call);
}

llvm::Expected<llvm::Function *> getOrCreateSpecialization(
    llvm::Module &module, llvm::Function &callee,
    llvm::ArrayRef<CallbackBinding> bindings,
    std::map<std::string, llvm::Function *> &specializations,
    llvm::SmallVectorImpl<llvm::CallBase *> &worklist) {
  const std::string key = bindingKey(callee, bindings);
  if (auto found = specializations.find(key); found != specializations.end())
    return found->second;

  const std::string name = specializationName(key);
  if (module.getNamedValue(name))
    return invalid("reserved specialization symbol already exists: " + name);

  llvm::ValueToValueMapTy values;
  llvm::Function *clone = llvm::CloneFunction(&callee, values);
  clone->setName(name);
  clone->setLinkage(llvm::GlobalValue::InternalLinkage);
  clone->setVisibility(llvm::GlobalValue::DefaultVisibility);
  clone->setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
  clone->setDSOLocal(true);
  clone->setComdat(nullptr);
  for (const CallbackBinding &binding : bindings) {
    llvm::Argument *argument = clone->getArg(binding.argumentOrdinal);
    if (!argument || argument->getType() != binding.target->getType()) {
      clone->eraseFromParent();
      return invalid("cloned callback formal changed type");
    }
    argument->replaceAllUsesWith(binding.target);
  }
  if (llvm::verifyFunction(*clone)) {
    clone->eraseFromParent();
    return invalid("specialized callback dispatcher failed verification");
  }
  specializations.emplace(key, clone);
  appendCalls(*clone, worklist);
  return clone;
}

llvm::Error specializeExactConstantCallbackCallSites(llvm::Module &module) {
  llvm::SmallVector<llvm::CallBase *, 32> worklist;
  for (llvm::Function &function : module)
    appendCalls(function, worklist);

  std::map<std::string, llvm::Function *> specializations;
  for (std::size_t index = 0; index < worklist.size(); ++index) {
    llvm::CallBase *call = worklist[index];
    llvm::Function *callee = call->getCalledFunction();
    if (!callee)
      continue;
    llvm::SmallVector<CallbackBinding, 2> bindings =
        deriveBindings(*call, *callee);
    if (bindings.empty())
      continue;
    llvm::Expected<llvm::Function *> specialization = getOrCreateSpecialization(
        module, *callee, bindings, specializations, worklist);
    if (!specialization)
      return specialization.takeError();
    call->setCalledFunction(*specialization);
  }

  return llvm::Error::success();
}

llvm::Error normalizeProvenConstantCallbacks(llvm::Module &module) {
  llvm::SmallVector<llvm::CallBase *, 8> indirectCalls;
  for (llvm::Function &function : module)
    for (llvm::Instruction &instruction : llvm::instructions(function))
      if (auto *call = llvm::dyn_cast<llvm::CallBase>(&instruction);
          call && llvm::isa<llvm::CallInst, llvm::InvokeInst>(call) &&
          call->isIndirectCall())
        indirectCalls.push_back(call);
  if (indirectCalls.empty())
    return llvm::Error::success();

  llvm::ValueToValueMapTy mapping;
  std::unique_ptr<llvm::Module> probe = llvm::CloneModule(module, mapping);
  constexpr llvm::StringLiteral probeMetadata = "loom.constant_callback_probe";
  for (llvm::Function &function : *probe)
    for (llvm::Instruction &instruction : llvm::instructions(function))
      if (auto *call = llvm::dyn_cast<llvm::CallBase>(&instruction))
        call->setMetadata(probeMetadata, nullptr);
  for (auto [ordinal, call] : llvm::enumerate(indirectCalls)) {
    auto *cloned = llvm::dyn_cast_or_null<llvm::CallBase>(mapping.lookup(call));
    if (!cloned)
      return invalid("constant-callback probe lost an indirect call");
    llvm::Constant *value = llvm::ConstantInt::get(
        llvm::Type::getInt64Ty(module.getContext()), ordinal);
    cloned->setMetadata(
        probeMetadata, llvm::MDNode::get(module.getContext(),
                                         llvm::ConstantAsMetadata::get(value)));
  }

  llvm::LoopAnalysisManager loopAnalyses;
  llvm::FunctionAnalysisManager functionAnalyses;
  llvm::CGSCCAnalysisManager cgsccAnalyses;
  llvm::ModuleAnalysisManager moduleAnalyses;
  llvm::PassBuilder builder;
  builder.registerModuleAnalyses(moduleAnalyses);
  builder.registerCGSCCAnalyses(cgsccAnalyses);
  builder.registerFunctionAnalyses(functionAnalyses);
  builder.registerLoopAnalyses(loopAnalyses);
  builder.crossRegisterProxies(loopAnalyses, functionAnalyses, cgsccAnalyses,
                               moduleAnalyses);

  llvm::ModulePassManager pipeline;
  pipeline.addPass(llvm::IPSCCPPass(llvm::IPSCCPOptions().setFuncSpec(false)));
  pipeline.run(*probe, moduleAnalyses);

  for (llvm::Function &function : *probe) {
    for (llvm::Instruction &instruction : llvm::instructions(function)) {
      auto *call = llvm::dyn_cast<llvm::CallBase>(&instruction);
      if (!call)
        continue;
      llvm::MDNode *tag = call->getMetadata(probeMetadata);
      if (!tag || tag->getNumOperands() != 1)
        continue;
      auto *metadata =
          llvm::dyn_cast<llvm::ConstantAsMetadata>(tag->getOperand(0));
      auto *ordinal =
          metadata ? llvm::dyn_cast<llvm::ConstantInt>(metadata->getValue())
                   : nullptr;
      llvm::Function *target = call->getCalledFunction();
      if (!ordinal || !target ||
          ordinal->getZExtValue() >= indirectCalls.size())
        continue;
      llvm::CallBase *original = indirectCalls[ordinal->getZExtValue()];
      llvm::Function *originalTarget = module.getFunction(target->getName());
      if (!originalTarget || !matchesCall(*original, *originalTarget))
        continue;
      if (const auto *formal =
              llvm::dyn_cast<llvm::Argument>(original->getCalledOperand());
          formal && !isExactCallbackFormal(*formal, *originalTarget))
        continue;
      original->setCalledOperand(originalTarget);
    }
  }
  return llvm::Error::success();
}

} // namespace

llvm::Error canonicalizeExactLlvmCalls(llvm::Module &module) {
  if (llvm::verifyModule(module))
    return invalid("LLVM module failed verification");
  normalizeDirectAliases(module);
  if (llvm::Error error = normalizeProvenConstantCallbacks(module))
    return error;
  if (llvm::Error error = specializeExactConstantCallbackCallSites(module))
    return error;
  if (llvm::verifyModule(module))
    return invalid("exact call canonicalization produced invalid LLVM IR");
  return llvm::Error::success();
}

} // namespace loom::raising
