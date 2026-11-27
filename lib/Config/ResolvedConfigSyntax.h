#ifndef LOOM_CONFIG_RESOLVEDCONFIGSYNTAX_H
#define LOOM_CONFIG_RESOLVEDCONFIGSYNTAX_H

#include "Common/ResolvedPnrPolicy.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace loom::config_detail {

llvm::Error diagnostic(llvm::StringRef code, const llvm::Twine &key,
                       const llvm::Twine &detail = {});

struct ConfigSyntax final {
  enum class Kind { Null, Scalar, Mapping, Sequence };

  Kind kind = Kind::Null;
  std::string scalar;
  bool quoted = false;
  std::vector<std::pair<std::string, ConfigSyntax>> mapping;
  std::vector<ConfigSyntax> sequence;
};

class ClosedMapping final {
public:
  const ConfigSyntax *at(llvm::StringRef key) const {
    auto found = fields_.find(key);
    return found == fields_.end() ? nullptr : found->second;
  }

  static llvm::Expected<ClosedMapping>
  parse(const ConfigSyntax *node, const llvm::Twine &prefix,
        std::initializer_list<llvm::StringRef> required,
        std::initializer_list<llvm::StringRef> optional = {}) {
    const std::string prefixString = prefix.str();
    if (!node || node->kind != ConfigSyntax::Kind::Mapping)
      return diagnostic("config_type_mismatch", prefixString,
                        "expected mapping");

    ClosedMapping parsed;
    llvm::StringSet<> allowed;
    for (llvm::StringRef field : required)
      allowed.insert(field);
    for (llvm::StringRef field : optional)
      allowed.insert(field);

    for (const auto &[keyStorage, value] : node->mapping) {
      llvm::StringRef key(keyStorage);
      const std::string fieldKey =
          (llvm::Twine(prefixString) + "." + key).str();
      if (!allowed.count(key))
        return diagnostic("config_unknown_key", fieldKey);
      if (!parsed.fields_.try_emplace(key, &value).second)
        return diagnostic("config_duplicate_key", fieldKey);
    }
    for (llvm::StringRef field : required)
      if (!parsed.fields_.count(field))
        return diagnostic("config_missing_required_profile", prefixString,
                          field);
    return parsed;
  }

private:
  llvm::StringMap<const ConfigSyntax *> fields_;
};

llvm::Expected<std::string> requireScalarString(const ConfigSyntax *node,
                                                const llvm::Twine &key);
llvm::Expected<std::uint64_t> requireU64(const ConfigSyntax *node,
                                         const llvm::Twine &key);
llvm::Expected<std::uint64_t> requirePositiveU64(const ConfigSyntax *node,
                                                 const llvm::Twine &key);
llvm::Expected<std::uint32_t> requireU32(const ConfigSyntax *node,
                                         const llvm::Twine &key);
llvm::Expected<const std::vector<ConfigSyntax> *>
requireSequence(const ConfigSyntax *node, const llvm::Twine &key);

enum class ConfigInputKind { Authoring, Resolved };
enum class PnrPolicyDomain { Spatial, System };

llvm::Expected<ResolvedPnrPolicyConfig>
parsePnrPolicy(const ConfigSyntax *node, const llvm::Twine &key,
               PnrPolicyDomain domain, ConfigInputKind inputKind);

} // namespace loom::config_detail

#endif // LOOM_CONFIG_RESOLVEDCONFIGSYNTAX_H
