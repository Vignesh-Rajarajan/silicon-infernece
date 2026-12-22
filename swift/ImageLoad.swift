//! Decode PNG/JPEG/HEIC screenshots to packed RGB8 via ImageIO (macOS).

import Foundation
import ImageIO
import CoreGraphics

@_cdecl("silicon_load_image_rgb")
public func silicon_load_image_rgb(
    _ path: UnsafePointer<CChar>?,
    _ outW: UnsafeMutablePointer<Int32>?,
    _ outH: UnsafeMutablePointer<Int32>?,
    _ outRgb: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?
) -> Int32 {
    guard let path else { return -1 }
    let url = URL(fileURLWithPath: String(cString: path))
    return decodeRgb(CGImageSourceCreateWithURL(url as CFURL, nil), outW, outH, outRgb)
}

@_cdecl("silicon_decode_image_rgb")
public func silicon_decode_image_rgb(
    _ bytes: UnsafePointer<UInt8>?,
    _ len: Int,
    _ outW: UnsafeMutablePointer<Int32>?,
    _ outH: UnsafeMutablePointer<Int32>?,
    _ outRgb: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?
) -> Int32 {
    guard let bytes, len > 0 else { return -1 }
    let data = Data(bytes: bytes, count: len)
    return decodeRgb(CGImageSourceCreateWithData(data as CFData, nil), outW, outH, outRgb)
}

/// Small compressed files can expand enormously; refuse before allocating.
private let maxPixels = 100_000_000

private func decodeRgb(
    _ source: CGImageSource?,
    _ outW: UnsafeMutablePointer<Int32>?,
    _ outH: UnsafeMutablePointer<Int32>?,
    _ outRgb: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?
) -> Int32 {
    guard let outW, let outH, let outRgb else { return -1 }
    guard let source, let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else { return -2 }
    let width = image.width
    let height = image.height
    if width <= 0 || height <= 0 || width > maxPixels / height { return -3 }
    let bytesPerRow = width * 4
    var rgba = [UInt8](repeating: 0, count: height * bytesPerRow)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
    let ok: Bool = rgba.withUnsafeMutableBytes { ptr in
        guard let ctx = CGContext(
            data: ptr.baseAddress,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else { return false }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return true
    }
    if !ok { return -4 }
    let rgbCount = width * height * 3
    let rgb = UnsafeMutablePointer<UInt8>.allocate(capacity: rgbCount)
    for y in 0..<height {
        for x in 0..<width {
            let si = y * bytesPerRow + x * 4
            let di = (y * width + x) * 3
            rgb[di] = rgba[si]
            rgb[di + 1] = rgba[si + 1]
            rgb[di + 2] = rgba[si + 2]
        }
    }
    outW.pointee = Int32(width)
    outH.pointee = Int32(height)
    outRgb.pointee = rgb
    return 0
}

@_cdecl("silicon_free_image_rgb")
public func silicon_free_image_rgb(_ ptr: UnsafeMutablePointer<UInt8>?) {
    ptr?.deallocate()
}
