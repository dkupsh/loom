#ifndef LOOM_PNR_CORRECTION_OPERATION_TABLE_H
#define LOOM_PNR_CORRECTION_OPERATION_TABLE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace loom::pnr {

llvm::ArrayRef<llvm::StringRef> correctionOperationTable();
llvm::StringRef correctionOperationTableDigest();

} // namespace loom::pnr

#endif // LOOM_PNR_CORRECTION_OPERATION_TABLE_H
