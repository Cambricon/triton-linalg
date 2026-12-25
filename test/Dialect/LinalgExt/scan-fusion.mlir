// RUN: triton-linalg-opt %s -transform-interpreter -split-input-file | FileCheck %s

// A consumer requests [16, 24). For a forward scan the prefix [0, 16)
// contributes to every element of the tile.
// CHECK-LABEL: func.func @forward
// CHECK: scf.execute_region
// CHECK: tensor.extract_slice {{.*}}[0] [24] [1]
// CHECK: %[[SCAN:.*]]:2 = linalg_ext.scan
// CHECK: tensor.extract_slice %[[SCAN]]#0[16] [8] [1]
module attributes {transform.with_named_sequence} {
  func.func @forward(%input: tensor<64xf32>, %out: tensor<64xf32>, %init: tensor<f32>) -> tensor<8xf32> {
    %s:2 = linalg_ext.scan ins(%input : tensor<64xf32>)
        outs(%out, %init : tensor<64xf32>, tensor<f32>)
        dimensions = [0] reverse = false inclusive = true {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %sum = arith.addf %x, %acc : f32
        linalg_ext.yield %sum, %sum : f32, f32
    } -> tensor<64xf32>, tensor<f32>
    %tile = scf.execute_region -> tensor<8xf32> {
      %slice = tensor.extract_slice %s#0[16] [8] [1] : tensor<64xf32> to tensor<8xf32>
      scf.yield %slice : tensor<8xf32>
    }
    return %tile : tensor<8xf32>
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %scan = transform.structured.match ops{["linalg_ext.scan"]} in %root : (!transform.any_op) -> !transform.any_op
    %region = transform.structured.match ops{["scf.execute_region"]} in %root : (!transform.any_op) -> !transform.any_op
    %fused, %new = transform.structured.fuse_into_containing_op %scan into %region
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

// A reverse scan needs the suffix [16, 64).
// CHECK-LABEL: func.func @reverse
// CHECK: scf.execute_region
// CHECK: tensor.extract_slice {{.*}}[16] [48] [1]
// CHECK: %[[REV:.*]]:2 = linalg_ext.scan
// CHECK: tensor.extract_slice %[[REV]]#0[0] [8] [1]
module attributes {transform.with_named_sequence} {
  func.func @reverse(%input: tensor<64xf32>, %out: tensor<64xf32>, %init: tensor<f32>) -> tensor<8xf32> {
    %s:2 = linalg_ext.scan ins(%input : tensor<64xf32>)
        outs(%out, %init : tensor<64xf32>, tensor<f32>)
        dimensions = [0] reverse = true inclusive = false {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %sum = arith.addf %x, %acc : f32
        linalg_ext.yield %sum, %sum : f32, f32
    } -> tensor<64xf32>, tensor<f32>
    %tile = scf.execute_region -> tensor<8xf32> {
      %slice = tensor.extract_slice %s#0[16] [8] [1] : tensor<64xf32> to tensor<8xf32>
      scf.yield %slice : tensor<8xf32>
    }
    return %tile : tensor<8xf32>
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %scan = transform.structured.match ops{["linalg_ext.scan"]} in %root : (!transform.any_op) -> !transform.any_op
    %region = transform.structured.match ops{["scf.execute_region"]} in %root : (!transform.any_op) -> !transform.any_op
    %fused, %new = transform.structured.fuse_into_containing_op %scan into %region
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

// Runtime offsets arise when the consumer is tiled across workers.
// CHECK-LABEL: func.func @dynamic_offset
// CHECK: scf.execute_region
// CHECK: %[[END:.*]] = arith.addi %arg3,
// CHECK: tensor.extract_slice %arg0[0] [%[[END]]] [1]
// CHECK: %[[DYN:.*]]:2 = linalg_ext.scan
// CHECK: tensor.extract_slice %[[DYN]]#0[%arg3] [8] [1]
module attributes {transform.with_named_sequence} {
  func.func @dynamic_offset(%input: tensor<64xf32>, %out: tensor<64xf32>, %init: tensor<f32>, %offset: index) -> tensor<8xf32> {
    %s:2 = linalg_ext.scan ins(%input : tensor<64xf32>)
        outs(%out, %init : tensor<64xf32>, tensor<f32>)
        dimensions = [0] reverse = false inclusive = true {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %sum = arith.addf %x, %acc : f32
        linalg_ext.yield %sum, %sum : f32, f32
    } -> tensor<64xf32>, tensor<f32>
    %tile = scf.execute_region -> tensor<8xf32> {
      %slice = tensor.extract_slice %s#0[%offset] [8] [1] : tensor<64xf32> to tensor<8xf32>
      scf.yield %slice : tensor<8xf32>
    }
    return %tile : tensor<8xf32>
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %scan = transform.structured.match ops{["linalg_ext.scan"]} in %root : (!transform.any_op) -> !transform.any_op
    %region = transform.structured.match ops{["scf.execute_region"]} in %root : (!transform.any_op) -> !transform.any_op
    %fused, %new = transform.structured.fuse_into_containing_op %scan into %region
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}


// -----

// The accumulator has one fewer dimension and is result #1.
// CHECK-LABEL: func.func @accumulator
// CHECK: scf.execute_region
// CHECK: tensor.extract_slice %arg0[1, 0] [2, 64] [1, 1]
// CHECK: %[[ACC:.*]]:2 = linalg_ext.scan
// CHECK: scf.yield %[[ACC]]#1
module attributes {transform.with_named_sequence} {
  func.func @accumulator(%input: tensor<4x64xf32>, %out: tensor<4x64xf32>, %init: tensor<4xf32>) -> tensor<2xf32> {
    %s:2 = linalg_ext.scan ins(%input : tensor<4x64xf32>)
        outs(%out, %init : tensor<4x64xf32>, tensor<4xf32>)
        dimensions = [1] reverse = false inclusive = true {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %sum = arith.addf %x, %acc : f32
        linalg_ext.yield %sum, %sum : f32, f32
    } -> tensor<4x64xf32>, tensor<4xf32>
    %tile = scf.execute_region -> tensor<2xf32> {
      %slice = tensor.extract_slice %s#1[1] [2] [1] : tensor<4xf32> to tensor<2xf32>
      scf.yield %slice : tensor<2xf32>
    }
    return %tile : tensor<2xf32>
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %scan = transform.structured.match ops{["linalg_ext.scan"]} in %root : (!transform.any_op) -> !transform.any_op
    %region = transform.structured.match ops{["scf.execute_region"]} in %root : (!transform.any_op) -> !transform.any_op
    %fused, %new = transform.structured.fuse_into_containing_op %scan into %region
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
