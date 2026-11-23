"""ONNX CNN classifier vision node with throttled mtime checks and reentrant C++ export."""

from __future__ import annotations

from collections import Counter, deque
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, register_node

_STAT_CHECK_INTERVAL_S = 1.0


def _cpp_onnx_classifier(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    cv_in = ctx.in_var(node, 1, "std::vector<std::vector<cv::Point>>{}")
    outs = ctx.out_vars(node)
    p = node.params
    onnx_raw = str(p.get("onnx_path", "models/smiley_32x32.onnx"))
    onnx_path = onnx_raw.replace("\\", "\\\\").replace('"', '\\"')
    conf_th = float(p.get("conf_thresh", 0.55))
    max_rois = max(1, int(p.get("max_rois", 4)))
    t_votes = max(1, int(p.get("temporal_votes", 3)))
    cls_list = ["cognitive", "happy", "neutral", "sad", "unknown"]
    in_sz = 32
    use_otsu = str(p.get("preprocess", "auto")).lower() == "otsu"
    lbl_p = Path(onnx_raw).with_suffix(".labels.json")
    if lbl_p.is_file():
        try:
            _meta = json.loads(lbl_p.read_text(encoding="utf-8"))
            cls_list = list(_meta.get("classes", cls_list))
            in_sz = int(_meta.get("input_size", in_sz))
            if str(p.get("preprocess", "auto")).lower() == "auto":
                use_otsu = str(_meta.get("preprocess", "gray")).lower() == "otsu"
        except Exception:
            pass
    cls_cpp = ", ".join(f'"{c}"' for c in cls_list)
    out_txt = outs[1] if len(outs) > 1 else f"txt_{nid}"

    ctx.member_decls.extend([
        f"    cv::dnn::Net net_{nid}_;",
        f"    std::vector<std::string> cls_{nid}_ = {{{cls_cpp}}};",
        f"    std::deque<std::string> hist_{nid}_;",
    ])
    ctx.ctor_inits.append(f'        net_{nid}_ = cv::dnn::readNetFromONNX("{onnx_path}");')

    ctx.lines.extend([
        f"    std::vector<cv::Mat> patches_{nid};",
        f"    cv::Mat src_g_{nid} = ensure_gray(src_bgr);",
        f"    for (size_t ci = 0; ci < {cv_in}.size() && static_cast<int>(patches_{nid}.size()) < {max_rois}; ++ci) {{",
        f"        cv::Rect br = cv::boundingRect({cv_in}[ci]);",
        f"        int side = std::max(br.width, br.height) + 8;",
        f"        int cx_r = br.x + br.width / 2, cy_r = br.y + br.height / 2;",
        f"        int sx0 = cx_r - side / 2, sy0 = cy_r - side / 2, sx1 = sx0 + side, sy1 = sy0 + side;",
        f"        int ix0 = std::max(0, sx0), iy0 = std::max(0, sy0), ix1 = std::min(src_g_{nid}.cols, sx1), iy1 = std::min(src_g_{nid}.rows, sy1);",
        f"        if (ix1 <= ix0 || iy1 <= iy0) continue;",
        f"        cv::Mat sub = src_g_{nid}(cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0));",
        f"        if (ix0 != sx0 || iy0 != sy0 || ix1 != sx1 || iy1 != sy1)",
        f"            cv::copyMakeBorder(sub, sub, iy0 - sy0, sy1 - iy1, ix0 - sx0, sx1 - ix1, cv::BORDER_CONSTANT, cv::Scalar(255));",
        f"        double pmn = 0.0, pmx = 0.0; cv::minMaxLoc(sub, &pmn, &pmx);",
        f"        if (pmx - pmn >= 8.0) {{",
        f"            cv::Mat rz; cv::resize(sub, rz, cv::Size({in_sz}, {in_sz}), 0, 0, cv::INTER_AREA);",
        f"            if ({'true' if use_otsu else 'false'}) cv::threshold(rz, rz, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);",
        f"            patches_{nid}.push_back(rz);",
        f"        }}",
        f"    }}",
        f"    if (patches_{nid}.empty()) {{",
        f"        cv::Mat gray_{nid} = ensure_gray({iv});",
        f"        double mn_{nid} = 0.0, mx_{nid} = 0.0; cv::minMaxLoc(gray_{nid}, &mn_{nid}, &mx_{nid});",
        f"        if (mx_{nid} - mn_{nid} >= 8.0) {{",
        f"            cv::Mat rz; cv::resize(gray_{nid}, rz, cv::Size({in_sz}, {in_sz}), 0, 0, cv::INTER_AREA);",
        f"            if ({'true' if use_otsu else 'false'}) cv::threshold(rz, rz, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);",
        f"            patches_{nid}.push_back(rz);",
        f"        }}",
        f"    }}",
        f"    cv::Mat {outs[0]};",
        f"    std::string {out_txt};",
        f"    if (!patches_{nid}.empty()) {{",
        f"        cv::Mat blob_{nid} = cv::dnn::blobFromImages(patches_{nid}, 1.0 / 255.0, cv::Size({in_sz}, {in_sz}), cv::Scalar(), false, false);",
        f"        net_{nid}_.setInput(blob_{nid});",
        f"        cv::Mat logits_{nid} = net_{nid}_.forward();",
        f"        int ncls = logits_{nid}.cols;",
        f"        int best_row = 0; std::string cname = \"unknown\"; double best_c = 0.0, best_score = -1.0;",
        f"        for (int ri = 0; ri < logits_{nid}.rows; ++ri) {{",
        f"            const float* lp = logits_{nid}.ptr<float>(ri);",
        f"            float max_l = *std::max_element(lp, lp + ncls);",
        f"            double sum_e = 0.0; std::vector<double> probs(ncls);",
        f"            for (int i = 0; i < ncls; ++i) {{ probs[i] = std::exp(lp[i] - max_l); sum_e += probs[i]; }}",
        f"            int bi = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());",
        f"            double bc = probs[bi] / (sum_e + 1e-12);",
        f'            std::string cn = bi < static_cast<int>(cls_{nid}_.size()) ? cls_{nid}_[bi] : ("cls" + std::to_string(bi));',
        f'            double sc = bc + ((bc >= {conf_th:.3f} && cn != "unknown") ? 1.0 : 0.0);',
        f"            if (sc > best_score) {{ best_score = sc; best_row = ri; cname = cn; best_c = bc; }}",
        f"        }}",
        f"        bool acc = best_c >= {conf_th:.3f};",
        f"        hist_{nid}_.push_back(acc ? cname : \"\");",
        f"        if (static_cast<int>(hist_{nid}_.size()) > {t_votes}) hist_{nid}_.pop_front();",
        f"        if (hist_{nid}_.size() >= 2) {{",
        f"            std::map<std::string, int> vc; int top_v = 0; std::string top_s;",
        f"            for (const auto& s : hist_{nid}_) if (!s.empty() && ++vc[s] > top_v) {{ top_v = vc[s]; top_s = s; }}",
        f"            if (!top_s.empty() && top_v >= 2) {{ cname = top_s; acc = true; }}",
        f"        }}",
        f'        {out_txt} = (acc ? "" : "? (") + cname + " " + std::to_string(static_cast<int>(std::round(best_c * 100.0))) + "%" + (acc ? "" : ")");',
        f'        if (acc && cname != "unknown") {{ _last_cnn_label = {out_txt}; _has_victim = true; }}',
        f"        cv::resize(ensure_bgr(patches_{nid}[best_row]), {outs[0]}, cv::Size(128, 128), 0, 0, cv::INTER_NEAREST);",
        f'        cv::putText({outs[0]}, {out_txt}, cv::Point(6, 20), cv::FONT_HERSHEY_SIMPLEX, 0.50, acc ? cv::Scalar(60, 255, 110) : cv::Scalar(0, 180, 255), 2);',
        f"    }} else {{",
        f"        {outs[0]} = cv::Mat::zeros(128, 128, CV_8UC3);",
        f"    }}",
    ])


def _get_file_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@register_node(
    op="onnx_classifier",
    category="ROI / Smiley",
    label="ONNX Classifier",
    inputs=[("ROI", "image"), ("Contours", "contours")],
    outputs=[("Annotated", "image"), ("Label", "text")],
    default_params={
        "onnx_path": "models/smiley_32x32.onnx",
        "conf_thresh": 0.55,
        "max_rois": 4,
        "temporal_votes": 3,
        "preprocess": "auto",
    },
    params_spec={
        "onnx_path": str_param(),
        "conf_thresh": float_param(0.1, 0.99, 0.01),
        "max_rois": int_param(1, 16, 1),
        "temporal_votes": int_param(1, 15, 1),
        "preprocess": enum_param(['Auto (model meta)', 'Gray', 'Otsu'], values=['auto', 'gray', 'otsu']),
    },
    cpp_emit_fn=_cpp_onnx_classifier,
)
def eval_onnx_classifier(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    p = node.params
    src_bgr = ctx.src_bgr
    img = ctx.get_in(node, 0)
    contours_in = ctx.get_in(node, 1) if len(node.inputs) > 1 else None
    has_img = img is not None and isinstance(img, np.ndarray) and img.size > 0
    has_cnts = isinstance(contours_in, list) and len(contours_in) > 0
    if not has_img and not has_cnts:
        node.last_info = "no input"
        return None

    onnx_path_str = str(p.get("onnx_path", "models/smiley_32x32.onnx")).strip()
    conf_thresh = float(p.get("conf_thresh", 0.55))

    now = time.monotonic()
    cached = ctx.graph._onnx_cache.get(onnx_path_str)
    need_load = cached is None
    if cached is not None:
        last_check_ts = cached[0]
        if now - last_check_ts >= _STAT_CHECK_INTERVAL_S:
            lbl_path_str = str(Path(onnx_path_str).with_suffix(".labels.json"))
            cur_mtime = (_get_file_mtime(onnx_path_str), _get_file_mtime(lbl_path_str))
            if cur_mtime[0] == 0.0:
                ctx.graph._onnx_cache.pop(onnx_path_str, None)
                cached = None
                need_load = True
            elif cur_mtime != cached[1]:
                need_load = True
            else:
                ctx.graph._onnx_cache[onnx_path_str] = (now, cached[1], cached[2], cached[3], cached[4], cached[5])

    if need_load:
        onnx_file = Path(onnx_path_str)
        if not onnx_file.is_file():
            base_vis = img if has_img else np.zeros((128, 128, 3), dtype=np.uint8)
            vis = cv2.resize(
                base_vis if base_vis.ndim == 3 else cv2.cvtColor(base_vis, cv2.COLOR_GRAY2BGR),
                (128, 128),
                interpolation=cv2.INTER_NEAREST,
            )
            cv2.putText(vis, "NO ONNX", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 2, cv2.LINE_AA)
            node.last_info = "missing .onnx"
            ctx.set_out(node, 0, vis)
            return vis

        labels_file = onnx_file.with_suffix(".labels.json")
        mtime = (_get_file_mtime(onnx_path_str), _get_file_mtime(str(labels_file)))
        net = cv2.dnn.readNetFromONNX(str(onnx_file))
        classes = ["happy", "sad", "neutral", "unknown"]
        in_sz = 32
        meta_prep = "gray"
        if labels_file.is_file():
            try:
                meta = json.loads(labels_file.read_text(encoding="utf-8"))
                classes = list(meta.get("classes", classes))
                in_sz = int(meta.get("input_size", in_sz))
                meta_prep = str(meta.get("preprocess", "gray"))
            except Exception:
                pass
        cached = (now, mtime, net, classes, in_sz, meta_prep)
        ctx.graph._onnx_cache[onnx_path_str] = cached

    _, _, net, classes, in_sz, meta_prep = cached
    prep_p = str(p.get("preprocess", "auto")).lower()
    use_otsu = (meta_prep == "otsu") if prep_p == "auto" else (prep_p == "otsu")
    max_rois = max(1, int(p.get("max_rois", 4)))

    patches: list[np.ndarray] = []
    if has_cnts:
        patch_src = img if has_img else src_bgr
        src_gray = cv2.cvtColor(patch_src, cv2.COLOR_BGR2GRAY) if patch_src.ndim == 3 else patch_src
        for c_r in sorted(contours_in, key=cv2.contourArea, reverse=True)[:max_rois]:
            rx, ry, rbw, rbh = cv2.boundingRect(c_r)
            side = max(rbw, rbh) + 8
            cx_r, cy_r = rx + rbw * 0.5, ry + rbh * 0.5
            sx0, sy0 = int(round(cx_r - side * 0.5)), int(round(cy_r - side * 0.5))
            sx1, sy1 = sx0 + side, sy0 + side
            ix0, iy0 = max(0, sx0), max(0, sy0)
            ix1, iy1 = min(src_gray.shape[1], sx1), min(src_gray.shape[0], sy1)
            sub = src_gray[iy0:iy1, ix0:ix1]
            if sub.size == 0:
                continue
            if ix0 != sx0 or iy0 != sy0 or ix1 != sx1 or iy1 != sy1:
                sub = cv2.copyMakeBorder(
                    sub, iy0 - sy0, sy1 - iy1, ix0 - sx0, sx1 - ix1, cv2.BORDER_CONSTANT, value=255
                )
            if int(sub.max()) - int(sub.min()) >= 8:
                patches.append(sub)

    if not patches and has_img:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if int(gray.max()) - int(gray.min()) >= 8:
            patches.append(gray)

    if not patches:
        vis = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.putText(vis, "NO ROI", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 2, cv2.LINE_AA)
        node.last_info = "no ROI"
        if hasattr(node, "_vote_hist"):
            node._vote_hist.clear()
        ctx.set_out(node, 0, vis)
        ctx.set_out(node, 1, "")
        return vis

    prep_list: list[np.ndarray] = []
    for patch in patches:
        rz = cv2.resize(patch, (in_sz, in_sz), interpolation=cv2.INTER_AREA)
        if use_otsu:
            _, rz = cv2.threshold(rz, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        prep_list.append(rz)

    blob = np.stack([r.astype(np.float32) * (1.0 / 255.0) for r in prep_list], axis=0)[:, None, :, :]
    net.setInput(blob)
    all_logits = net.forward().reshape(len(prep_list), -1).astype(np.float64)

    best_row = 0
    best_cls = "unknown"
    best_conf = 0.0
    best_score = -1.0
    for ri in range(len(prep_list)):
        lg = all_logits[ri] - float(np.max(all_logits[ri]))
        pr = np.exp(lg)
        pr /= float(np.sum(pr)) + 1e-12
        ci = int(np.argmax(pr))
        cf = float(pr[ci])
        cn = classes[ci] if ci < len(classes) else f"cls{ci}"
        score = cf + (1.0 if (cf >= conf_thresh and cn.lower() != "unknown") else 0.0)
        if score > best_score:
            best_score = score
            best_row = ri
            best_cls = cn
            best_conf = cf

    resized = prep_list[best_row]
    cls_name = best_cls
    accepted = best_conf >= conf_thresh

    t_votes = max(1, int(p.get("temporal_votes", 1)))
    if t_votes > 1:
        hist = getattr(node, "_vote_hist", None)
        if hist is None or hist.maxlen != t_votes:
            hist = deque(maxlen=t_votes)
            setattr(node, "_vote_hist", hist)
        hist.append(cls_name if accepted else "")
        if len(hist) >= 2:
            top_lbl, top_cnt = Counter(hist).most_common(1)[0]
            if top_lbl and top_cnt >= 2:
                cls_name = top_lbl
                accepted = True

    vis = cv2.resize(
        cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR),
        (128, 128),
        interpolation=cv2.INTER_NEAREST,
    )
    col = (60, 255, 110) if accepted else (0, 180, 255)
    lbl = f"{cls_name} {best_conf * 100:.0f}%"
    cv2.putText(vis, lbl, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
    node.last_info = lbl if accepted else f"? ({lbl})"
    if accepted and cls_name.lower() != "unknown":
        ctx.graph.last_detection = (cls_name.lower(), best_conf)
    ctx.set_out(node, 0, vis)
    ctx.set_out(node, 1, node.last_info)
    return vis
