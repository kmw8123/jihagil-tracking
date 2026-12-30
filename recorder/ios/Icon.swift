// Build-time vector artwork. No external resources or fonts.
import AppKit
import ImageIO
let here = URL(fileURLWithPath: "App/Assets.xcassets")
let app = here.appendingPathComponent("AppIcon.appiconset")
try FileManager.default.createDirectory(at: app, withIntermediateDirectories: true)
try #"{"info":{"version":1,"author":"xcode"}}"#.write(to: here.appendingPathComponent("Contents.json"), atomically: true, encoding: .utf8)
try #"{"images":[{"filename":"Icon.png","idiom":"universal","platform":"ios","size":"1024x1024"}],"info":{"version":1,"author":"xcode"}}"#.write(to: app.appendingPathComponent("Contents.json"), atomically: true, encoding: .utf8)
let rgb = CGColorSpaceCreateDeviceRGB()
let g = CGContext(data: nil, width: 1024, height: 1024, bitsPerComponent: 8, bytesPerRow: 4096, space: rgb, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
let mint = CGColor(red: 0.65, green: 0.985, blue: 0.84, alpha: 1)
let dark = CGColor(red: 0, green: 0.37, blue: 0.32, alpha: 1)
let white = CGColor(gray: 1, alpha: 1)
g.setFillColor(dark)
g.fill(CGRect(x: 0,y: 0,width: 1024,height: 1024))
g.setStrokeColor(white)
g.setLineWidth(84)
g.setLineCap(.round)
g.move(to: CGPoint(x: 257,y: 260))
g.addLine(to: CGPoint(x: 650,y: 260))
g.addCurve(to: CGPoint(x: 650,y: 510),control1: CGPoint(x: 815,y: 260),control2: CGPoint(x: 815,y: 510))
g.addLine(to: CGPoint(x: 371,y: 510))
g.addCurve(to: CGPoint(x: 371,y: 760),control1: CGPoint(x: 205,y: 510),control2: CGPoint(x: 205,y: 760))
g.addLine(to: CGPoint(x: 762,y: 760))
g.strokePath()
for point in [CGPoint(x: 257,y: 260),CGPoint(x: 762,y: 760)] {
    g.setFillColor(mint)
    g.fillEllipse(in: CGRect(x: point.x-99,y: point.y-99,width: 198,height: 198))
    g.setFillColor(dark)
    g.fillEllipse(in: CGRect(x: point.x-41,y: point.y-41,width: 82,height: 82))
}
let destination = CGImageDestinationCreateWithURL(app.appendingPathComponent("Icon.png") as CFURL, "public.png" as CFString, 1, nil)!
CGImageDestinationAddImage(destination, g.makeImage()!, nil)
precondition(CGImageDestinationFinalize(destination))
