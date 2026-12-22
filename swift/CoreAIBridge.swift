//! C-ABI bridge that loads a Gemma 4 Core AI `.aimodel` and runs `prefill_128` / `decode`
//! on the Apple Neural Engine via `CoreAI.framework` (macOS 27+).

import CoreAI
import CoreVideo
import Foundation
import IOSurface

/// `kv_cache_{k_0, k_1, v_0, v_1}`, in that order.
private let kvShapes = [[12, 1, 544, 256], [3, 1, 4096, 512], [12, 1, 256, 544], [3, 1, 512, 4096]]

/// An F16 surface laid out as `shape` with no row padding: width is the last dimension, and
/// the leading dimensions are stacked into the height.
private func makeKVSurface(shape: [Int]) throws -> IOSurface {
    let width = shape[shape.count - 1]
    let height = shape.dropLast().reduce(1, *)
    guard let surface = IOSurface(properties: [
        .width: width, .height: height, .bytesPerElement: 2, .bytesPerRow: width * 2,
        .pixelFormat: kCVPixelFormatType_OneComponent16Half,
    ]), surface.bytesPerRow == width * 2, surface.lock(options: [], seed: nil) == 0 else {
        throw NSError(domain: "CoreAIBridge", code: 5, userInfo: [NSLocalizedDescriptionKey: "cannot create a KV cache surface"])
    }
    memset(surface.baseAddress, 0, width * height * 2)
    return surface
}

final class CoreAIHandle: @unchecked Sendable {
    let model: AIModel
    let prefill: InferenceFunction
    let decode: InferenceFunction
    /// The KV caches. `run` reads an IOSurface where it is, whereas it copies an input that
    /// views ordinary memory. Each is locked for CPU access except while a function runs.
    let kv: [IOSurface]

    init(model: AIModel, prefill: InferenceFunction, decode: InferenceFunction) throws {
        self.model = model
        self.prefill = prefill
        self.decode = decode
        self.kv = try kvShapes.map(makeKVSurface)
    }

    deinit {
        for surface in kv { surface.unlock(options: [], seed: nil) }
    }
}

private func copyIntoNDArray(_ array: inout NDArray, bytes: UnsafeRawPointer, count: Int) {
    array.mutableRawView().withUnsafeMutableBytes { ptr, _, _ in
        ptr.copyMemory(from: bytes, byteCount: count)
    }
}

private func copyFromNDArray(_ array: NDArray, bytes: UnsafeMutableRawPointer, count: Int) {
    array.rawView().withUnsafeBytes { ptr, _, _ in
        bytes.copyMemory(from: ptr, byteCount: count)
    }
}

private func makeArray(shape: [Int], scalar: NDArray.ScalarType, src: UnsafeRawPointer?, byteCount: Int) throws -> NDArray {
    var array = NDArray(shape: shape, scalarType: scalar)
    if let src, byteCount > 0 {
        copyIntoNDArray(&array, bytes: src, count: byteCount)
    }
    return array
}

private func f16BitsToF32(_ bits: UInt16) -> Float {
    let sign = UInt32(bits >> 15) << 31
    let exp = UInt32((bits >> 10) & 0x1f)
    let mant = UInt32(bits & 0x03ff)
    if exp == 0 {
        if mant == 0 { return Float(bitPattern: sign) }
        var m = mant
        var e: UInt32 = 127 - 14
        while (m & 0x0400) == 0 {
            m <<= 1
            e -= 1
        }
        m &= 0x03ff
        return Float(bitPattern: sign | (e << 23) | (m << 13))
    }
    if exp == 31 {
        return Float(bitPattern: sign | 0x7f80_0000 | (mant << 13))
    }
    return Float(bitPattern: sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

private func blockOn<T>(_ work: @escaping () async throws -> T) throws -> T {
    let sem = DispatchSemaphore(value: 0)
    var result: Result<T, Error>!
    Task {
        do {
            result = .success(try await work())
        } catch {
            result = .failure(error)
        }
        sem.signal()
    }
    sem.wait()
    return try result.get()
}

@_cdecl("coreai_model_load")
public func coreai_model_load(_ aimodelDir: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    guard let aimodelDir else { return nil }
    let path = String(cString: aimodelDir)
    let url = URL(fileURLWithPath: path)
    do {
        let handle: CoreAIHandle = try blockOn {
            let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
            let model = try await AIModel(contentsOf: url, options: options)
            guard let prefill = try model.loadFunction(named: "prefill_128") else {
                throw NSError(domain: "CoreAIBridge", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing prefill_128"])
            }
            guard let decode = try model.loadFunction(named: "decode") else {
                throw NSError(domain: "CoreAIBridge", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing decode"])
            }
            return try CoreAIHandle(model: model, prefill: prefill, decode: decode)
        }
        return Unmanaged.passRetained(handle).toOpaque()
    } catch {
        fputs("coreai_model_load failed: \(error)\n", stderr)
        return nil
    }
}

@_cdecl("coreai_model_free")
public func coreai_model_free(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr else { return }
    Unmanaged<CoreAIHandle>.fromOpaque(ptr).release()
}

/// The CPU address and element count of KV cache `index`. The caller may read and write it
/// until its next `coreai_run_*` call.
@_cdecl("coreai_kv_cache")
public func coreai_kv_cache(
    _ modelPtr: UnsafeMutableRawPointer?,
    _ index: Int32,
    _ count: UnsafeMutablePointer<Int>?
) -> UnsafeMutablePointer<UInt16>? {
    guard let modelPtr, let count, kvShapes.indices.contains(Int(index)) else { return nil }
    let handle = Unmanaged<CoreAIHandle>.fromOpaque(modelPtr).takeUnretainedValue()
    count.pointee = kvShapes[Int(index)].reduce(1, *)
    return handle.kv[Int(index)].baseAddress.bindMemory(to: UInt16.self, capacity: count.pointee)
}

@_cdecl("coreai_run_prefill_128")
public func coreai_run_prefill_128(
    _ modelPtr: UnsafeMutableRawPointer?,
    _ embeddings: UnsafePointer<Float>?,
    _ maskGlobal: UnsafePointer<Float>?,
    _ maskLocal: UnsafePointer<Float>?,
    _ ple: UnsafePointer<Float>?,
    _ posCos: UnsafePointer<Float>?,
    _ posLocalCos: UnsafePointer<Float>?,
    _ posLocalSin: UnsafePointer<Float>?,
    _ posSin: UnsafePointer<Float>?,
    _ outK0: UnsafeMutablePointer<UInt16>?,
    _ outK1: UnsafeMutablePointer<UInt16>?,
    _ outV0: UnsafeMutablePointer<UInt16>?,
    _ outV1: UnsafeMutablePointer<UInt16>?
) -> Int32 {
    guard let modelPtr, let embeddings,
          let maskGlobal, let maskLocal, let ple, let posCos, let posLocalCos,
          let posLocalSin, let posSin, let outK0, let outK1, let outV0, let outV1
    else { return -1 }
    let handle = Unmanaged<CoreAIHandle>.fromOpaque(modelPtr).takeUnretainedValue()
    do {
        try blockOn {
            let embeddings = try makeArray(shape: [1, 128, 1536], scalar: .float32, src: embeddings, byteCount: 128 * 1536 * 4)
            let maskGlobal = try makeArray(shape: [1, 1, 128, 4224], scalar: .float32, src: maskGlobal, byteCount: 128 * 4224 * 4)
            let maskLocal = try makeArray(shape: [1, 1, 128, 672], scalar: .float32, src: maskLocal, byteCount: 128 * 672 * 4)
            let perLayerEmbeddings = try makeArray(shape: [1, 128, 35, 256], scalar: .float32, src: ple, byteCount: 128 * 35 * 256 * 4)
            let posEmbCos = try makeArray(shape: [1, 128, 1, 512], scalar: .float32, src: posCos, byteCount: 128 * 512 * 4)
            let posEmbLocalCos = try makeArray(shape: [1, 128, 1, 256], scalar: .float32, src: posLocalCos, byteCount: 128 * 256 * 4)
            let posEmbLocalSin = try makeArray(shape: [1, 128, 1, 256], scalar: .float32, src: posLocalSin, byteCount: 128 * 256 * 4)
            let posEmbSin = try makeArray(shape: [1, 128, 1, 512], scalar: .float32, src: posSin, byteCount: 128 * 512 * 4)
            let k0 = handle.kv[0], k1 = handle.kv[1], v0 = handle.kv[2], v1 = handle.kv[3]
            for surface in handle.kv { surface.unlock(options: [], seed: nil) }
            defer { for surface in handle.kv { surface.lock(options: [], seed: nil) } }
            var inputs = InferenceFunction.Inputs()
            inputs.insert(embeddings, for: "embeddings")
            inputs.insert(maskGlobal, for: "mask_global")
            inputs.insert(maskLocal, for: "mask_local")
            inputs.insert(perLayerEmbeddings, for: "per_layer_embeddings")
            inputs.insert(posEmbCos, for: "pos_emb_cos")
            inputs.insert(posEmbLocalCos, for: "pos_emb_local_cos")
            inputs.insert(posEmbLocalSin, for: "pos_emb_local_sin")
            inputs.insert(posEmbSin, for: "pos_emb_sin")
            inputs.insert(NDArray.RawView(ioSurface: k0, scalarType: .float16, shape: kvShapes[0]), for: "kv_cache_k_0")
            inputs.insert(NDArray.RawView(ioSurface: k1, scalarType: .float16, shape: kvShapes[1]), for: "kv_cache_k_1")
            inputs.insert(NDArray.RawView(ioSurface: v0, scalarType: .float16, shape: kvShapes[2]), for: "kv_cache_v_0")
            inputs.insert(NDArray.RawView(ioSurface: v1, scalarType: .float16, shape: kvShapes[3]), for: "kv_cache_v_1")
            var outputs = try await handle.prefill.run(inputs: inputs)
            func takeF16(_ name: String, _ dst: UnsafeMutablePointer<UInt16>, _ count: Int) throws {
                guard let value = outputs.remove(name), let array = value.ndArray else {
                    throw NSError(domain: "CoreAIBridge", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing \(name)"])
                }
                copyFromNDArray(array, bytes: dst, count: count * 2)
            }
            try takeF16("kv_slice_k_0", outK0, 12 * 128 * 256)
            try takeF16("kv_slice_k_1", outK1, 3 * 128 * 512)
            try takeF16("kv_slice_v_0", outV0, 12 * 256 * 128)
            try takeF16("kv_slice_v_1", outV1, 3 * 512 * 128)
        }
        return 0
    } catch {
        fputs("coreai_run_prefill_128 failed: \(error)\n", stderr)
        return -2
    }
}

@_cdecl("coreai_run_decode")
public func coreai_run_decode(
    _ modelPtr: UnsafeMutableRawPointer?,
    _ embeddings: UnsafePointer<Float>?,
    _ maskGlobal: UnsafePointer<Float>?,
    _ maskLocal: UnsafePointer<Float>?,
    _ ple: UnsafePointer<Float>?,
    _ posCos: UnsafePointer<Float>?,
    _ posLocalCos: UnsafePointer<Float>?,
    _ posLocalSin: UnsafePointer<Float>?,
    _ posSin: UnsafePointer<Float>?,
    _ outK0: UnsafeMutablePointer<UInt16>?,
    _ outK1: UnsafeMutablePointer<UInt16>?,
    _ outV0: UnsafeMutablePointer<UInt16>?,
    _ outV1: UnsafeMutablePointer<UInt16>?,
    _ logitsOut: UnsafeMutablePointer<Float>?
) -> Int32 {
    guard let modelPtr, let embeddings,
          let maskGlobal, let maskLocal, let ple, let posCos, let posLocalCos,
          let posLocalSin, let posSin, let outK0, let outK1, let outV0, let outV1,
          let logitsOut
    else { return -1 }
    let handle = Unmanaged<CoreAIHandle>.fromOpaque(modelPtr).takeUnretainedValue()
    do {
        try blockOn {
            let embeddings = try makeArray(shape: [1, 1, 1536], scalar: .float32, src: embeddings, byteCount: 1536 * 4)
            let maskGlobal = try makeArray(shape: [1, 1, 1, 4097], scalar: .float32, src: maskGlobal, byteCount: 4097 * 4)
            let maskLocal = try makeArray(shape: [1, 1, 1, 545], scalar: .float32, src: maskLocal, byteCount: 545 * 4)
            let perLayerEmbeddings = try makeArray(shape: [1, 1, 35, 256], scalar: .float32, src: ple, byteCount: 35 * 256 * 4)
            let posEmbCos = try makeArray(shape: [1, 1, 1, 512], scalar: .float32, src: posCos, byteCount: 512 * 4)
            let posEmbLocalCos = try makeArray(shape: [1, 1, 1, 256], scalar: .float32, src: posLocalCos, byteCount: 256 * 4)
            let posEmbLocalSin = try makeArray(shape: [1, 1, 1, 256], scalar: .float32, src: posLocalSin, byteCount: 256 * 4)
            let posEmbSin = try makeArray(shape: [1, 1, 1, 512], scalar: .float32, src: posSin, byteCount: 512 * 4)
            let k0 = handle.kv[0], k1 = handle.kv[1], v0 = handle.kv[2], v1 = handle.kv[3]
            for surface in handle.kv { surface.unlock(options: [], seed: nil) }
            defer { for surface in handle.kv { surface.lock(options: [], seed: nil) } }
            var inputs = InferenceFunction.Inputs()
            inputs.insert(embeddings, for: "embeddings")
            inputs.insert(maskGlobal, for: "mask_global")
            inputs.insert(maskLocal, for: "mask_local")
            inputs.insert(perLayerEmbeddings, for: "per_layer_embeddings")
            inputs.insert(posEmbCos, for: "pos_emb_cos")
            inputs.insert(posEmbLocalCos, for: "pos_emb_local_cos")
            inputs.insert(posEmbLocalSin, for: "pos_emb_local_sin")
            inputs.insert(posEmbSin, for: "pos_emb_sin")
            inputs.insert(NDArray.RawView(ioSurface: k0, scalarType: .float16, shape: kvShapes[0]), for: "kv_cache_k_0")
            inputs.insert(NDArray.RawView(ioSurface: k1, scalarType: .float16, shape: kvShapes[1]), for: "kv_cache_k_1")
            inputs.insert(NDArray.RawView(ioSurface: v0, scalarType: .float16, shape: kvShapes[2]), for: "kv_cache_v_0")
            inputs.insert(NDArray.RawView(ioSurface: v1, scalarType: .float16, shape: kvShapes[3]), for: "kv_cache_v_1")
            var outputs = try await handle.decode.run(inputs: inputs)
            func takeF16(_ name: String, _ dst: UnsafeMutablePointer<UInt16>, _ count: Int) throws {
                guard let value = outputs.remove(name), let array = value.ndArray else {
                    throw NSError(domain: "CoreAIBridge", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing \(name)"])
                }
                copyFromNDArray(array, bytes: dst, count: count * 2)
            }
            try takeF16("kv_slice_k_0", outK0, 12 * 1 * 256)
            try takeF16("kv_slice_k_1", outK1, 3 * 1 * 512)
            try takeF16("kv_slice_v_0", outV0, 12 * 256 * 1)
            try takeF16("kv_slice_v_1", outV1, 3 * 512 * 1)
            guard let logitsVal = outputs.remove("logits"), let logitsArr = logitsVal.ndArray else {
                throw NSError(domain: "CoreAIBridge", code: 4, userInfo: [NSLocalizedDescriptionKey: "missing logits"])
            }
            if logitsArr.scalarType == .float32 {
                copyFromNDArray(logitsArr, bytes: logitsOut, count: 262144 * 4)
            } else {
                var tmp = [UInt16](repeating: 0, count: 262144)
                tmp.withUnsafeMutableBytes { buf in
                    copyFromNDArray(logitsArr, bytes: buf.baseAddress!, count: 262144 * 2)
                }
                for i in 0..<262144 {
                    logitsOut[i] = f16BitsToF32(tmp[i])
                }
            }
        }
        return 0
    } catch {
        fputs("coreai_run_decode failed: \(error)\n", stderr)
        return -2
    }
}
