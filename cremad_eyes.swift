// Eye positions in the CREMA-D frames, from the face landmarks of Apple's Vision framework (macOS 27.3).
// usage: swiftc -O cremad_eyes.swift -o eyes && ./eyes <file with one image path per line> > eyes.csv
// One line per image: name, then x and y of the eye on the left and of the eye on the right of the
// picture, in pixels from the upper left corner. An eye is the mean of its outline points. A line
// without numbers means that no face was found. Runs on the CPU, one image at a time.
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import Vision

let paths = try! String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8).split(separator: "\n").map(String.init)
let cpu = MLComputeDevice.allComputeDevices.first { if case .cpu = $0 { return true } else { return false } }!
for p in paths {
  autoreleasepool {
    var line = ((p as NSString).lastPathComponent as NSString).deletingPathExtension
    if let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil), let im = CGImageSourceCreateImageAtIndex(s, 0, nil) {
      let W = Double(im.width), H = Double(im.height)
      let r = VNDetectFaceLandmarksRequest()
      for k in (try! r.supportedComputeStageDevices).keys { r.setComputeDevice(cpu, for: k) }
      try! VNImageRequestHandler(cgImage: im, orientation: .up, options: [:]).perform([r])
      func center(_ q: VNFaceLandmarkRegion2D) -> (Double, Double) {
        let z = q.pointsInImage(imageSize: CGSize(width: W, height: H)), n = Double(z.count)
        return (z.reduce(0) { $0 + Double($1.x) } / n, H - z.reduce(0) { $0 + Double($1.y) } / n)
      }
      if let f = (r.results ?? []).max(by: { $0.boundingBox.width < $1.boundingBox.width }), let a = f.landmarks?.leftEye, let b = f.landmarks?.rightEye {
        let e = [center(a), center(b)].sorted { $0.0 < $1.0 }
        line += String(format: ",%.2f,%.2f,%.2f,%.2f", e[0].0, e[0].1, e[1].0, e[1].1)
      }
    }
    print(line)
  }
}
