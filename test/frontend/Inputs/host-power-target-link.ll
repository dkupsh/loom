target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-elf"

@order = internal global i32 3, align 4

define internal void @window(ptr noalias %out, float %exponent) {
entry:
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %index = uitofp i64 %i to float
  %base = fmul float %index, 0.125
  %value = call float @llvm.pow.f32(float %base, float %exponent)
  %output = fmul float %value, 0.5
  %element = getelementptr inbounds float, ptr %out, i64 %i
  store float %output, ptr %element, align 4
  %next = add nuw nsw i64 %i, 1
  %continue = icmp ne i64 %next, 16
  br i1 %continue, label %body, label %done

done:
  ret void
}

define i32 @main() {
entry:
  %output = alloca [16 x float], align 4
  %order = load i32, ptr @order, align 4
  %exponent = sitofp i32 %order to float
  call void @window(ptr %output, float %exponent)
  %second = getelementptr inbounds float, ptr %output, i64 8
  %value = load float, ptr %second, align 4
  %equal = fcmp oeq float %value, 0.5
  %failure = select i1 %equal, i32 0, i32 1
  ret i32 %failure
}

declare float @llvm.pow.f32(float, float)
