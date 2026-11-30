target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-unknown-elf"


define internal void @helper(ptr %p, i16 %v) noinline {
  %a = mul i16 %v, %v
  %b = add i16 %a, %v
  store i16 %b, ptr %p, align 1
  ret void
}

define internal void @write(ptr %slot, i16 %packed) noinline {
  %pointer = load ptr, ptr %slot, align 8
  call void @helper(ptr %pointer, i16 %packed)
  store i16 %packed, ptr %pointer, align 1
  %next = getelementptr inbounds i8, ptr %pointer, i64 2
  store ptr %next, ptr %slot, align 8
  ret void
}

define i32 @main() {
  %data = alloca [2 x i8], align 1
  %slot = alloca ptr, align 8
  store ptr %data, ptr %slot, align 8
  call void @write(ptr %slot, i16 4660)
  %observed = load i16, ptr %data, align 1
  %matches = icmp eq i16 %observed, 4660
  %result = select i1 %matches, i32 0, i32 1
  ret i32 %result
}
