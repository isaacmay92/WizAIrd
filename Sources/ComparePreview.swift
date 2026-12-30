import SwiftUI
import UIKit

/// Full-screen look at an upscaled picture, with the save choices.
struct UpscalePreview<Actions: View>: View {
    let upscaled: UIImage
    let original: UIImage?
    let message: String?
    let onClose: () -> Void
    @ViewBuilder let actions: Actions

    @State private var showOriginal = false
    @State private var showControls = true

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            ZoomableImage(image: showOriginal ? (original ?? upscaled) : upscaled) {
                withAnimation { showControls.toggle() }
            }
            .ignoresSafeArea()

            if showControls {
                VStack(spacing: 10) {
                    HStack {
                        Button("Close", systemImage: "xmark", action: onClose)
                            .labelStyle(.iconOnly)
                            .buttonStyle(.glass)
                        Spacer()
                        Button(showOriginal ? "Showing Original" : "Showing Upscaled") { showOriginal.toggle() }
                            .buttonStyle(.glass)
                            .disabled(original == nil)
                    }
                    Spacer()
                    if let message {
                        Text(message)
                            .font(.footnote)
                            .multilineTextAlignment(.center)
                            .padding(10)
                            .glassEffect(in: .rect(cornerRadius: 14))
                    }
                    VStack(spacing: 8) { actions }
                        .padding(14)
                        .glassEffect(in: .rect(cornerRadius: 28))
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 6)
            }
        }
        .statusBarHidden(!showControls)
    }
}

/// Pinch, double-tap and drag. Swapping the image keeps the zoom and position, for comparing.
struct ZoomableImage: UIViewRepresentable {
    let image: UIImage
    let onTap: () -> Void

    func makeUIView(context: Context) -> ImageScrollView { ImageScrollView() }

    func updateUIView(_ view: ImageScrollView, context: Context) {
        view.onTap = onTap
        view.show(image)
    }
}

final class ImageScrollView: UIScrollView, UIScrollViewDelegate {
    var onTap: (() -> Void)?
    private let imageView = UIImageView()
    private var laidOutSize: CGSize = .zero

    init() {
        super.init(frame: .zero)
        delegate = self
        showsVerticalScrollIndicator = false
        showsHorizontalScrollIndicator = false
        contentInsetAdjustmentBehavior = .never
        addSubview(imageView)

        let double = UITapGestureRecognizer(target: self, action: #selector(doubleTapped))
        double.numberOfTapsRequired = 2
        let single = UITapGestureRecognizer(target: self, action: #selector(singleTapped))
        single.require(toFail: double)
        addGestureRecognizer(double)
        addGestureRecognizer(single)
    }

    required init?(coder: NSCoder) { fatalError("Not used") }

    func show(_ image: UIImage) {
        guard imageView.image !== image else { return }
        // The first picture sets the layout; later ones reuse its frame.
        let first = imageView.image == nil
        imageView.image = image
        if first { setNeedsLayout() }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard bounds.size != laidOutSize, bounds.width > 0,
              let image = imageView.image, image.size.width > 0 else { return }
        laidOutSize = bounds.size
        zoomScale = 1
        let scale = min(bounds.width / image.size.width, bounds.height / image.size.height)
        let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
        imageView.frame = CGRect(origin: .zero, size: size)
        contentSize = size
        // Allow zooming well past one image pixel per screen point.
        maximumZoomScale = max(10, image.size.width * image.scale / max(size.width, 1) * 2)
        centerContent()
        contentOffset = CGPoint(x: -contentInset.left, y: -contentInset.top)
    }

    private func centerContent() {
        let x = max((bounds.width - contentSize.width) / 2, 0)
        let y = max((bounds.height - contentSize.height) / 2, 0)
        contentInset = UIEdgeInsets(top: y, left: x, bottom: y, right: x)
    }

    func viewForZooming(in scrollView: UIScrollView) -> UIView? { imageView }
    func scrollViewDidZoom(_ scrollView: UIScrollView) { centerContent() }

    @objc private func singleTapped() { onTap?() }

    @objc private func doubleTapped(_ gesture: UITapGestureRecognizer) {
        if zoomScale > 1.01 {
            setZoomScale(1, animated: true)
            return
        }
        let point = gesture.location(in: imageView)
        let size = CGSize(width: bounds.width / 4, height: bounds.height / 4)
        zoom(to: CGRect(x: point.x - size.width / 2, y: point.y - size.height / 2,
                        width: size.width, height: size.height), animated: true)
    }
}
