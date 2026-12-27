"""Single-image CUDA inference for the project's torchvision SSDLite320.

Keep class competition, thresholds, per-class top-k, batched NMS and the final
global detection limit. Performing the 90 top-k selections together avoids
per-class CUDA synchronizations. CPU and training use torchvision directly.
"""

from __future__ import annotations


def infer_cuda(model, image):
    import torch
    from torchvision.ops import batched_nms, clip_boxes_to_image

    if model.training:
        raise ValueError("SSDLite inference requires model.eval()")
    batch, _ = model.transform([image])
    features = list(model.backbone(batch.tensors).values())
    head = model.head(features)
    anchors = model.anchor_generator(batch, features)[0]
    decoded = model.box_coder.decode_single(head["bbox_regression"][0], anchors)
    decoded = clip_boxes_to_image(decoded, batch.image_sizes[0])

    # Columns in the classification head include background at index zero.
    scores = head["cls_logits"][0].softmax(-1)[:, 1:].T
    values, ids = scores.topk(min(scores.size(1), model.topk_candidates), dim=1)
    valid = values > model.score_thresh
    classes, ranks = torch.where(valid)
    boxes = decoded[ids[classes, ranks]]
    probabilities = values[classes, ranks]
    labels = classes + 1
    kept = batched_nms(boxes, probabilities, labels, model.nms_thresh)[: model.detections_per_img]
    result = {"boxes": boxes[kept], "scores": probabilities[kept], "labels": labels[kept]}
    return model.transform.postprocess([result], batch.image_sizes, [image.shape[-2:]])[0]
