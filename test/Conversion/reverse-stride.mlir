// RUN: triton-linalg-opt --convert-triton-to-linalg --canonicalize --cse -split-input-file %s | FileCheck %s

// A descending source must use offset[1] - offset[0]. The destination
// still walks forward and should retain its static unit stride.
// CHECK-LABEL: func.func @reverse_load
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: %[[FIRST:.*]] = tensor.extract %[[OFFSETS:[a-zA-Z0-9_]+]][%[[ZERO]]]
// CHECK: %[[SECOND:.*]] = tensor.extract %[[OFFSETS]][%[[ONE]]]
// CHECK: %[[DELTA:.*]] = arith.subi %[[SECOND]], %[[FIRST]] : i32
// CHECK: %[[STRIDE:.*]] = arith.index_cast %[[DELTA]] : i32 to index
// CHECK: aux.view {{.*}}strides: [%[[STRIDE]]]
// CHECK: aux.view {{.*}}strides: [1]
tt.func @reverse_load(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  %i = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %last = arith.constant dense<63> : tensor<64xi32>
  %rev = arith.subi %last, %i : tensor<64xi32>
  %x = tt.splat %src : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %p = tt.addptr %x, %rev : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  %v = tt.load %p : tensor<64x!tt.ptr<f32>>
  %y = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %q = tt.addptr %y, %i : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  tt.store %q, %v : tensor<64x!tt.ptr<f32>>
  tt.return
}

// -----

// Both load and store use (63 - i) * 32. Neither stride may become +32.
// CHECK-LABEL: func.func @reverse_strided_copy
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: %[[FIRST:.*]] = tensor.extract %[[OFFSETS:[a-zA-Z0-9_]+]][%[[ZERO]]]
// CHECK: %[[SECOND:.*]] = tensor.extract %[[OFFSETS]][%[[ONE]]]
// CHECK: %[[DELTA:.*]] = arith.subi %[[SECOND]], %[[FIRST]] : i32
// CHECK: %[[STRIDE:.*]] = arith.index_cast %[[DELTA]] : i32 to index
// CHECK: aux.view {{.*}}strides: [%[[STRIDE]]]
// CHECK: aux.view {{.*}}strides: [%[[STRIDE]]]
tt.func @reverse_strided_copy(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  %i = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %last = arith.constant dense<63> : tensor<64xi32>
  %rev = arith.subi %last, %i : tensor<64xi32>
  %h = arith.constant dense<32> : tensor<64xi32>
  %offset = arith.muli %rev, %h : tensor<64xi32>
  %x = tt.splat %src : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %p = tt.addptr %x, %offset : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  %v = tt.load %p : tensor<64x!tt.ptr<f32>>
  %y = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %q = tt.addptr %y, %offset : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  tt.store %q, %v : tensor<64x!tt.ptr<f32>>
  tt.return
}
