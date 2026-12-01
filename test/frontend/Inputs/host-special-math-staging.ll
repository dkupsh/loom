target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-elf"

@count = internal global i32 3, align 4
@samples = internal constant [16 x float] [
  float 4.0, float 2.0, float 1.0, float 1.0,
  float 1.0, float 1.0, float 1.0, float 1.0,
  float 1.0, float 1.0, float 1.0, float 1.0,
  float 1.0, float 1.0, float 1.0, float 1.0
], align 4

define internal void @transform(ptr %input, ptr %output, i32 %size) {
entry:
  %empty = icmp eq i32 %size, 0
  %exponent = sitofp i32 %size to float
  br i1 %empty, label %done, label %loop

loop:
  %remaining = phi i32 [ %size, %entry ], [ %next, %loop ]
  %ordinal = sub i32 %size, %remaining
  %source = getelementptr inbounds float, ptr %input, i32 %ordinal
  %value = load float, ptr %source, align 4
  %log = call float @llvm.log.f32(float %value)
  %wide = fpext float %log to double
  %exp = call double @llvm.exp.f64(double %wide)
  %out = fptrunc double %exp to float
  %dest = getelementptr inbounds float, ptr %output, i32 %ordinal
  %ordered = fcmp ord float %log, %log
  %result = select i1 %ordered, float %out, float 0.0
  %power = call float @llvm.pow.f32(float %value, float %exponent)
  %scaled = fmul float %result, %power
  store float %scaled, ptr %dest, align 4
  %next = add i32 %remaining, -1
  %more = icmp ne i32 %next, 0
  br i1 %more, label %loop, label %done

done:
  ret void
}

define i32 @main() {
entry:
  %output = alloca [16 x float], align 4
  call void @llvm.memset.p0.i64(ptr %output, i8 0, i64 64, i1 false)
  %actual = load i32, ptr @count, align 4
  %size = and i32 %actual, 15
  call void @transform(ptr @samples, ptr %output, i32 %size)
  %first = load float, ptr %output, align 4
  %match = fcmp oeq float %first, 256.0
  %failure = select i1 %match, i32 0, i32 1
  ret i32 %failure
}

declare float @llvm.log.f32(float)
declare double @llvm.exp.f64(double)
declare float @llvm.pow.f32(float, float)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
