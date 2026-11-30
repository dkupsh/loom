target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-elf"

$sample_matches = comdat any

define internal void @window(ptr noalias %out) {
entry:
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %index = uitofp i64 %i to double
  %angle = fmul double %index, 0.125
  %value = call double @llvm.cos.f64(double %angle)
  %output = fmul double %value, 0.5
  %element = getelementptr inbounds double, ptr %out, i64 %i
  store double %output, ptr %element, align 8
  %next = add nuw nsw i64 %i, 1
  %continue = icmp ne i64 %next, 16
  br i1 %continue, label %body, label %done

done:
  ret void
}

define i32 @main() {
entry:
  %output = alloca [2049 x double], align 8
  call void @window(ptr %output)
  %first = load double, ptr %output, align 8
  %equal = call i1 @sample_matches(double %first)
  %failure = select i1 %equal, i32 0, i32 1
  ret i32 %failure
}

declare double @llvm.cos.f64(double)

define linkonce_odr i1 @sample_matches(double %value) noinline optnone comdat {
entry:
  %matches = fcmp oeq double %value, 0.5
  ret i1 %matches
}
