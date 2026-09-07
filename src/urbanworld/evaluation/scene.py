"""Scene layout, LAION aesthetics and adjacent-frame consistency."""

from .data import evaluate_samples, image, require_files
from .metrics import ImageMetrics, select_device


def layout(samples, names, device, size, edge_threshold):
    metric = ImageMetrics(names, device, size, edge_threshold)

    def score(sample):
        require_files(sample, "image", "reference")
        return metric(sample["image"], sample["reference"])

    return evaluate_samples(samples, score)


def aesthetic(samples, weights, device, batch_size):
    import torch
    import clip

    selected = select_device(device)
    model, transform = clip.load("ViT-L/14", device=selected)
    model.eval()
    head = torch.nn.Linear(768, 1).to(selected)
    head.load_state_dict(torch.load(weights, map_location=selected, weights_only=True))
    head.eval()

    records = []
    for offset in range(0, len(samples), batch_size):
        tensors, valid = [], []
        for sample in samples[offset : offset + batch_size]:
            record = {
                "id": sample["id"],
                "method": sample["method"],
                "scores": {},
                "inputs": {"image": sample.get("image")},
            }
            records.append(record)
            try:
                require_files(sample, "image")
                tensors.append(transform(image(sample["image"])))
                valid.append(record)
            except (OSError, ValueError) as exc:
                record["error"] = str(exc)
        if tensors:
            with torch.no_grad():
                features = model.encode_image(torch.stack(tensors).to(selected))
                features = torch.nn.functional.normalize(features.float(), dim=-1)
                scores = head(features).flatten().tolist()
            for record, value in zip(valid, scores):
                record["scores"] = {"laion_aesthetic": value}
    return records


def consistency(samples, device, batch_size, stride=1, max_frames=0, dino_repo=None, dino_weights=None):
    import cv2
    import torch
    from PIL import Image
    from torchvision import transforms

    selected = select_device(device)
    if bool(dino_repo) != bool(dino_weights):
        raise ValueError("Provide both --dino-repo and --dino-weights for local DINOv2 loading")
    if dino_repo:
        model = torch.hub.load(dino_repo, "dinov2_vits14", source="local", pretrained=False)
        model.load_state_dict(torch.load(dino_weights, map_location="cpu", weights_only=True))
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model = model.to(selected).eval()
    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    def score(sample):
        require_files(sample, "video")
        capture = cv2.VideoCapture(sample["video"])
        if not capture.isOpened():
            raise ValueError("Cannot open video")
        pending, previous, similarities = [], None, []
        frame_index, sampled = 0, 0

        def flush():
            nonlocal previous
            if not pending:
                return
            with torch.no_grad():
                features = model(torch.stack(pending).to(selected)).float()
                features = torch.nn.functional.normalize(features, dim=-1).cpu()
            for feature in features:
                if previous is not None:
                    similarities.append(float(torch.dot(previous, feature).item()))
                previous = feature
            pending.clear()

        try:
            while not max_frames or sampled < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % stride == 0:
                    pending.append(transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
                    sampled += 1
                    if len(pending) == batch_size:
                        flush()
                frame_index += 1
            flush()
        finally:
            capture.release()
        if not similarities:
            raise ValueError("Consistency requires at least two sampled frames")
        sample["sampled_frames"] = sampled
        return {"dino_adjacent": sum(similarities) / len(similarities)}

    records = evaluate_samples(samples, score)
    for sample, record in zip(samples, records):
        record["sampled_frames"] = sample.get("sampled_frames", 0)
    return records
