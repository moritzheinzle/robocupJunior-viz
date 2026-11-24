"""Cognitive 5-ring ray-sampler vision node."""

from __future__ import annotations

from collections import Counter
import math

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, register_node


# Equal-rings model: a read needs at least this fraction of ``num_rays`` valid (non-white) samples in EVERY ring,
# otherwise it is reported as ``? [partial]`` instead of a code built from the remaining rings (#167).
MIN_RING_VOTE_FRAC = 0.25
PARTIAL_INFO = "? [partial]"


def _min_ring_votes(num_rays: int) -> int:
    return max(1, math.ceil(MIN_RING_VOTE_FRAC * num_rays))


def _cpp_cognitive_rings(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    cv_in = ctx.in_var(node, 1, "std::vector<std::vector<cv::Point>>{}")
    cnn_in = ctx.in_var(node, 2, '""')
    outs = ctx.out_vars(node)
    p = node.params
    num_rays = max(4, min(64, int(p.get("num_rays", 16))))
    sat_th = int(p.get("sat_thresh", 55))
    val_blk = int(p.get("val_black", 65))
    gated = bool(p.get("only_when_cognitive", True))
    fixed = int(p.get("ring_model", 0)) == 1
    n_fix = max(2, min(5, int(p.get("ring_count", 5))))
    out_txt = outs[1] if len(outs) > 1 else f"cog_txt_{nid}"
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = ensure_bgr({iv}).clone();",
        f"    std::string {out_txt};",
        f"    bool run_cog_{nid} = true;",
    ])
    if gated:
        ctx.lines.append(
            f'    run_cog_{nid} = ({cnn_in}.find("cognitive") != std::string::npos && {cnn_in}.rfind("?", 0) != 0);'
        )
    ctx.lines.extend([
        f"    if (run_cog_{nid} && !{cv_in}.empty()) {{",
        f"        auto best_it = std::max_element({cv_in}.begin(), {cv_in}.end(), [](const auto& a, const auto& b){{ return cv::contourArea(a) < cv::contourArea(b); }});",
        f"        cv::RotatedRect el;",
        f"        bool el_ok_{nid} = false;",
        f"        if (best_it->size() >= 5) {{ try {{ el = cv::fitEllipse(*best_it); el_ok_{nid} = true; }} catch (const cv::Exception&) {{}} }}",
        f"        if (!el_ok_{nid}) {{ cv::Point2f cc; float cr = 4.0f; cv::minEnclosingCircle(*best_it, cc, cr); el = cv::RotatedRect(cc, cv::Size2f(cr * 2.0f, cr * 2.0f), 0.0f); }}",
        f"        float cx = el.center.x, cy = el.center.y, rx = std::max(4.0f, el.size.width * 0.5f), ry = std::max(4.0f, el.size.height * 0.5f);",
        f"        float ang_rad = el.angle * static_cast<float>(M_PI / 180.0);",
        f"        float cos_a = std::cos(ang_rad), sin_a = std::sin(ang_rad);",
        f"        cv::Mat hsv_{nid}; cv::cvtColor({outs[0]}, hsv_{nid}, cv::COLOR_BGR2HSV);",
        f"        cv::Mat blur_{nid}; cv::GaussianBlur({outs[0]}, blur_{nid}, cv::Size(5, 5), 1.2);",
        f"        std::vector<cv::Mat> ch_{nid}; cv::split(blur_{nid}, ch_{nid});",
        f"        cv::Mat eb_{nid}, eg_{nid}, er_{nid};",
        f"        cv::Canny(ch_{nid}[0], eb_{nid}, 50, 140); cv::Canny(ch_{nid}[1], eg_{nid}, 50, 140); cv::Canny(ch_{nid}[2], er_{nid}, 50, 140);",
        f"        cv::Mat edges_{nid} = cv::max(eb_{nid}, cv::max(eg_{nid}, er_{nid}));",
        f"        cv::Mat mask_in_{nid} = cv::Mat::zeros({outs[0]}.size(), CV_8UC1);",
        f"        cv::ellipse(mask_in_{nid}, el.center, cv::Size2f(std::max(3.0f, rx * 0.725f), std::max(3.0f, ry * 0.725f)), el.angle, 0, 360, cv::Scalar(255), -1);",
        f"        cv::Mat edges_m_{nid}; cv::bitwise_and(edges_{nid}, mask_in_{nid}, edges_m_{nid});",
        f"        std::vector<std::vector<cv::Point>> icnts_{nid}; cv::findContours(edges_m_{nid}, icnts_{nid}, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);",
        f"        float cx_in = cx, cy_in = cy, cx_mid = cx, cy_mid = cy, t_mid = 0.5f;",
        f"        double outer_a_{nid} = std::max(50.0, M_PI * rx * ry);",
        f"        double min_ia_{nid} = std::max(24.0, outer_a_{nid} * 0.015), max_ia_{nid} = outer_a_{nid} * 0.72;",
        f"        double best_sc_in_{nid} = -1.0, best_sc_mid_{nid} = -1.0;",
        f"        for (const auto& ic : icnts_{nid}) {{",
        f"            double ia = cv::contourArea(ic); if (ia < min_ia_{nid} || ia > max_ia_{nid}) continue;",
        f"            double perim = cv::arcLength(ic, true); if (perim <= 1e-3) continue;",
        f"            double circ = 4.0 * M_PI * ia / (perim * perim); if (circ < 0.45) continue;",
        f"            cv::Moments mm = cv::moments(ic);",
        f"            if (mm.m00 > 1e-3) {{",
        f"                float mx = static_cast<float>(mm.m10 / mm.m00), my = static_cast<float>(mm.m01 / mm.m00);",
        f"                float dxn = (mx - cx) * cos_a + (my - cy) * sin_a, dyn = -(mx - cx) * sin_a + (my - cy) * cos_a;",
        f"                double r2 = (dxn / std::max(rx, 1.0f)) * (dxn / std::max(rx, 1.0f)) + (dyn / std::max(ry, 1.0f)) * (dyn / std::max(ry, 1.0f));",
        f"                if (r2 < 0.28) {{",
        f"                    if (ia <= outer_a_{nid} * 0.26) {{",
        f"                        double sc = circ - 0.20 * (ia / (outer_a_{nid} * 0.26));",
        f"                        if (sc > best_sc_in_{nid}) {{ best_sc_in_{nid} = sc; cx_in = mx; cy_in = my; }}",
        f"                    }}",
        f"                    if (ia > outer_a_{nid} * 0.20 && ia <= outer_a_{nid} * 0.68 && circ > best_sc_mid_{nid}) {{",
        f"                        best_sc_mid_{nid} = circ; cx_mid = mx; cy_mid = my;",
        f"                        t_mid = std::clamp(static_cast<float>(std::sqrt(ia / outer_a_{nid})), 0.25f, 0.80f);",
        f"                    }}",
        f"                }}",
        f"            }}",
        f"        }}",
        f"        auto ray_pt_{nid} = [&](float tv, float ox, float oy) -> cv::Point2f {{",
        f"            float ccx = (tv <= t_mid) ? (cx_in + (tv / std::max(t_mid, 1e-4f)) * (cx_mid - cx_in)) : (cx_mid + ((tv - t_mid) / std::max(1.0f - t_mid, 1e-4f)) * (cx - cx_mid));",
        f"            float ccy = (tv <= t_mid) ? (cy_in + (tv / std::max(t_mid, 1e-4f)) * (cy_mid - cy_in)) : (cy_mid + ((tv - t_mid) / std::max(1.0f - t_mid, 1e-4f)) * (cy - cy_mid));",
        f"            return cv::Point2f(ccx + ox * tv, ccy + oy * tv);",
        f"        }};",
    ])
    if fixed:
        # Equal-width rings: sample the centre of ring k at t = 1 - (k + 0.5) / n on every ray, majority-vote per ring.
        # For n_fix == 5, also sample unblurred HSV at t = 0.44 and t = 0.56 to reject 4-ring decoys (edge at t = 0.50).
        ctx.lines.extend([
            f"        cv::Mat hsvm_{nid}; cv::medianBlur(hsv_{nid}, hsvm_{nid}, 3);",
            f"        auto hsv_code_{nid} = [&](const cv::Mat& img, const cv::Point2f& pf) -> char {{",
            f"            int px = std::lround(pf.x), py = std::lround(pf.y);",
            f"            if (px < 0 || px >= img.cols || py < 0 || py >= img.rows) return 0;",
            f"            cv::Vec3b hsv_p = img.at<cv::Vec3b>(py, px);",
            f"            if (hsv_p[2] < {val_blk}) return 'K';",
            f"            if (hsv_p[1] < {sat_th}) return 0;",
            f"            if (hsv_p[0] < 15 || hsv_p[0] >= 165) return 'R';",
            f"            if (hsv_p[0] < 42) return 'Y';",
            f"            if (hsv_p[0] < 92) return 'G';",
            f"            if (hsv_p[0] < 145) return 'B';",
            f"            return 'R';",
            f"        }};",
            f"        std::vector<std::vector<char>> rv_{nid}({n_fix});",
            f"        std::vector<char> mid_lo_{nid}, mid_hi_{nid};",
            f"        for (int ri = 0; ri < {num_rays}; ++ri) {{",
            f"            float th = 2.0f * static_cast<float>(M_PI) * ri / {num_rays};",
            f"            float lx = rx * std::cos(th), ly = ry * std::sin(th);",
            f"            float bx = cx + lx * cos_a - ly * sin_a, by = cy + lx * sin_a + ly * cos_a;",
            f"            float off_x = bx - cx, off_y = by - cy;",
            f"            for (int k = 0; k < {n_fix}; ++k) {{",
            f"                char code = hsv_code_{nid}(hsvm_{nid}, ray_pt_{nid}(1.0f - (k + 0.5f) / {n_fix}.0f, off_x, off_y));",
            f"                if (code) rv_{nid}[k].push_back(code);",
            f"            }}",
        ])
        if n_fix == 5:
            ctx.lines.extend([
                f"            char clo = hsv_code_{nid}(hsv_{nid}, ray_pt_{nid}(0.44f, off_x, off_y));",
                f"            if (clo) mid_lo_{nid}.push_back(clo);",
                f"            char chi = hsv_code_{nid}(hsv_{nid}, ray_pt_{nid}(0.56f, off_x, off_y));",
                f"            if (chi) mid_hi_{nid}.push_back(chi);",
            ])
        ctx.lines.extend([
            f"        }}",
            f"        std::string best_seq;",
            f"        bool partial_{nid} = false;",
            f"        for (const auto& votes : rv_{nid}) if (static_cast<int>(votes.size()) < {_min_ring_votes(num_rays)}) partial_{nid} = true;",
        ])
        if n_fix == 5:
            min_split = max(4, (num_rays + 1) // 2)
            ctx.lines.extend([
                f"        if (!partial_{nid} && static_cast<int>(mid_lo_{nid}.size()) >= {min_split} && static_cast<int>(mid_hi_{nid}.size()) >= {min_split}) {{",
                f"            auto top_vote = [](const std::vector<char>& v) {{",
                f"                char bc = v[0]; int bn = 0;",
                f"                for (char c : v) {{ int n = static_cast<int>(std::count(v.begin(), v.end(), c)); if (n > bn) {{ bn = n; bc = c; }} }}",
                f"                return std::pair<char, int>(bc, bn);",
                f"            }};",
                f"            auto lo_top = top_vote(mid_lo_{nid}); auto hi_top = top_vote(mid_hi_{nid});",
                f"            if (lo_top.first != hi_top.first && lo_top.second >= {min_split} && hi_top.second >= {min_split}) partial_{nid} = true;",
                f"        }}",
            ])
        ctx.lines.extend([
            f"        for (const auto& votes : rv_{nid}) {{",
            f"            if (partial_{nid}) break;",
            f"            char best_c = votes[0]; int best_n = 0;",
            f"            for (char c : votes) {{ int n = static_cast<int>(std::count(votes.begin(), votes.end(), c)); if (n > best_n) {{ best_n = n; best_c = c; }} }}",
            f"            best_seq.push_back(best_c);",
            f"        }}",
        ])
    else:
        ctx.lines.extend([
        f"        std::map<std::string, int> seq_votes;",
        f"        for (int ri = 0; ri < {num_rays}; ++ri) {{",
        f"            float th = 2.0f * static_cast<float>(M_PI) * ri / {num_rays};",
        f"            float lx = rx * std::cos(th), ly = ry * std::sin(th);",
        f"            float bx = cx + lx * cos_a - ly * sin_a, by = cy + lx * sin_a + ly * cos_a;",
        f"            float off_x = bx - cx, off_y = by - cy;",
        f"            std::vector<float> edge_ts{{1.0f}};",
        f"            for (int si = 0; si < 40; ++si) {{",
        f"                float tc = 0.86f - si * (0.80f / 39.0f);",
        f"                cv::Point2f pf = ray_pt_{nid}(tc, off_x, off_y);",
        f"                int px = std::lround(pf.x), py = std::lround(pf.y);",
        f"                if (px >= 0 && px < {outs[0]}.cols && py >= 0 && py < {outs[0]}.rows) {{",
        f"                    bool has_e = false;",
        f"                    for (int dy = -1; dy <= 1 && !has_e; ++dy) for (int dx = -1; dx <= 1; ++dx) {{",
        f"                        int nx = px + dx, ny = py + dy;",
        f"                        if (nx >= 0 && nx < edges_{nid}.cols && ny >= 0 && ny < edges_{nid}.rows && edges_{nid}.at<uchar>(ny, nx) > 0) {{ has_e = true; break; }}",
        f"                    }}",
        f"                    if (has_e && edge_ts.back() - tc >= 0.14f) edge_ts.push_back(tc);",
        f"                }}",
        f"            }}",
        f"            if (edge_ts.back() > 0.08f) edge_ts.push_back(0.0f); else edge_ts.back() = 0.0f;",
        f"            std::vector<float> sample_ts;",
        f"            if (edge_ts.size() == 2) {{ sample_ts.push_back(0.50f); }}",
        f"            else {{",
        f"                float min_dt = 1.0f;",
        f"                for (size_t ei = 0; ei + 1 < edge_ts.size(); ++ei) min_dt = std::min(min_dt, edge_ts[ei] - edge_ts[ei + 1]);",
        f"                bool is_five_ring = (min_dt < 0.30f) || (edge_ts[1] >= 0.72f);",
        f"                for (size_t ei = 0; ei + 1 < edge_ts.size(); ++ei) {{",
        f"                    float thi = edge_ts[ei], tlo = edge_ts[ei + 1], dt = thi - tlo;",
        f"                    int nsub = (is_five_ring && dt >= 0.34f) ? std::max(1, static_cast<int>(std::lround(dt / 0.20f))) : 1;",
        f"                    for (int k = 0; k < nsub; ++k) sample_ts.push_back(thi - (k + 0.5f) * (dt / nsub));",
        f"                }}",
        f"            }}",
        f"            std::string seq;",
        f"            for (size_t si = 0; si < sample_ts.size() && seq.size() < 5; ++si) {{",
        f"                cv::Point2f pf = ray_pt_{nid}(sample_ts[si], off_x, off_y);",
        f"                int px = std::lround(pf.x), py = std::lround(pf.y);",
        f"                if (px < 0 || px >= hsv_{nid}.cols || py < 0 || py >= hsv_{nid}.rows) continue;",
        f"                cv::Vec3b hsv_p = hsv_{nid}.at<cv::Vec3b>(py, px);",
        f"                char code = 0;",
        f"                if (hsv_p[2] < {val_blk}) code = 'K';",
        f"                else if (hsv_p[1] < {sat_th}) continue;",
        f"                else if (hsv_p[0] < 15 || hsv_p[0] >= 165) code = 'R';",
        f"                else if (hsv_p[0] < 42) code = 'Y';",
        f"                else if (hsv_p[0] < 92) code = 'G';",
        f"                else if (hsv_p[0] < 145) code = 'B';",
        f"                else code = 'R';",
        f"                seq.push_back(code);",
        f"            }}",
        f"            if (!seq.empty()) seq_votes[seq]++;",
        f"        }}",
        f"        std::string best_seq; int best_v = 0;",
        f"        for (const auto& kv : seq_votes) if (kv.second > best_v) {{ best_v = kv.second; best_seq = kv.first; }}",
        ])
    ctx.lines.extend([
        f"        int tot = 0; for (char c : best_seq) tot += (c == 'K' ? -2 : (c == 'R' ? -1 : (c == 'G' ? 1 : (c == 'B' ? 2 : 0))));",
        f'        std::string slbl = best_seq.empty() ? "?" : (tot == 2 ? "HARMED (2)" : (tot == 1 ? "STABLE (1)" : (tot == 0 ? "UNHARMED (0)" : ("SUM=" + std::to_string(tot)))));',
        f'        {out_txt} = slbl + " [" + best_seq + "]"; _last_cog_result = {out_txt};',
    ])
    if fixed:
        ctx.lines.append(f'        if (partial_{nid}) {{ {out_txt} = "{PARTIAL_INFO}"; _last_cog_result = {out_txt}; }}')
    ctx.lines.extend([
        f"        cv::ellipse({outs[0]}, el, cv::Scalar(60, 255, 110), 2);",
        f"        cv::drawMarker({outs[0]}, cv::Point(std::lround(cx_in), std::lround(cy_in)), cv::Scalar(255, 255, 0), cv::MARKER_CROSS, 10, 2);",
        f"    }}",
    ])


@register_node(
    op="cognitive_rings",
    category="ROI / Smiley",
    label="Cognitive Ray-Sampler",
    inputs=[("Img", "image"), ("Contours", "contours"), ("CNN", "text")],
    outputs=[("Annotated", "image"), ("Result", "text")],
    default_params={
        "num_rays": 16, "sat_thresh": 55, "val_black": 65, "index": 0, "only_when_cognitive": True,
        "ring_model": 0, "ring_count": 5,
    },
    params_spec={
        "num_rays": int_param(4, 48, 1),
        "sat_thresh": int_param(15, 160, 1),
        "val_black": int_param(15, 140, 1),
        "index": int_param(0, 5, 1),
        "only_when_cognitive": bool_param(),
        "ring_model": enum_param(["Edges (adaptive)", "Equal rings (fixed radii)"]),
        "ring_count": int_param(2, 5, 1),
    },
    cpp_emit_fn=_cpp_cognitive_rings,
)
def eval_cognitive_rings(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    p = node.params
    src_bgr = ctx.src_bgr
    img_in = ctx.get_in(node, 0)
    bgr = ensure_bgr(img_in) if img_in is not None else src_bgr
    contours = ctx.get_in(node, 1)
    cnn_txt_in = ctx.get_in(node, 2)
    ih, iw = bgr.shape[:2]
    vis = bgr.copy()
    has_onnx = any(n.op == "onnx_classifier" for n in ctx.graph.nodes.values())
    is_cog = False
    if isinstance(cnn_txt_in, str) and cnn_txt_in:
        is_cog = "cognitive" in cnn_txt_in.lower() and not cnn_txt_in.startswith("?")
    elif ctx.graph.last_detection is not None:
        is_cog = ctx.graph.last_detection[0] == "cognitive"

    if bool(p.get("only_when_cognitive", True)) and (isinstance(cnn_txt_in, str) or has_onnx) and not is_cog:
        cv2.putText(vis, "WAIT: CNN != cognitive", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 150), 1, cv2.LINE_AA)
        node.last_info = "gated"
        ctx.set_out(node, 0, vis)
        ctx.set_out(node, 1, "")
        return vis

    if contours:
        sorted_c = sorted(contours, key=cv2.contourArea, reverse=True)
        idx = min(max(0, int(p.get("index", 0))), len(sorted_c) - 1)
        c = sorted_c[idx]
        fitted = False
        if len(c) >= 5:
            try:
                (cx, cy), (w_e, h_e), ang_deg = cv2.fitEllipse(c)
                rx, ry = max(4.0, w_e * 0.5), max(4.0, h_e * 0.5)
                ang_rad = math.radians(ang_deg)
                fitted = True
            except cv2.error:
                fitted = False
        if not fitted:
            (cx, cy), rad = cv2.minEnclosingCircle(c)
            rx = ry = max(4.0, rad)
            ang_rad = 0.0
    else:
        cx, cy = iw * 0.5, ih * 0.5
        rx = ry = min(iw, ih) * 0.44
        ang_rad = 0.0

    num_rays = max(4, min(64, int(p.get("num_rays", 16))))
    sat_th = int(p.get("sat_thresh", 55))
    val_blk = int(p.get("val_black", 65))
    cos_a, sin_a = math.cos(ang_rad), math.sin(ang_rad)

    pad_r = max(rx, ry) * 1.15 + 6.0
    rx0 = max(0, int(math.floor(cx - pad_r)))
    ry0 = max(0, int(math.floor(cy - pad_r)))
    rx1 = min(iw, int(math.ceil(cx + pad_r)) + 1)
    ry1 = min(ih, int(math.ceil(cy + pad_r)) + 1)
    if rx1 - rx0 < 6 or ry1 - ry0 < 6:
        rx0, ry0, rx1, ry1 = 0, 0, iw, ih
    bgr_roi = bgr[ry0:ry1, rx0:rx1]
    rh, rw = bgr_roi.shape[:2]
    hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    hsv_med = cv2.medianBlur(hsv_roi, 3)

    cx_in, cy_in = cx, cy
    blur_roi = cv2.GaussianBlur(bgr_roi, (5, 5), 1.2)
    eb = cv2.Canny(blur_roi[:, :, 0], 50, 140)
    eg = cv2.Canny(blur_roi[:, :, 1], 50, 140)
    er = cv2.Canny(blur_roi[:, :, 2], 50, 140)
    edges_roi = np.maximum(eb, np.maximum(eg, er))
    mask_inner = np.zeros((rh, rw), dtype=np.uint8)
    cv2.ellipse(
        mask_inner,
        ((cx - rx0, cy - ry0), (max(6.0, rx * 1.45), max(6.0, ry * 1.45)), math.degrees(ang_rad)),
        255,
        -1,
    )
    edges_in = cv2.bitwise_and(edges_roi, mask_inner)
    in_cnts, _ = cv2.findContours(edges_in, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    outer_area = max(50.0, math.pi * rx * ry)
    min_in_area = max(24.0, outer_area * 0.015)
    max_in_area = outer_area * 0.72
    ring_cands: list[tuple[float, float, float, float]] = []
    for ic in in_cnts:
        ia = cv2.contourArea(ic)
        if not (min_in_area <= ia <= max_in_area):
            continue
        perim = cv2.arcLength(ic, True)
        if perim <= 1e-3:
            continue
        circ = 4.0 * math.pi * ia / (perim * perim)
        if circ < 0.45:
            continue
        mm = cv2.moments(ic)
        if mm["m00"] > 1e-3:
            mcx = mm["m10"] / mm["m00"] + rx0
            mcy = mm["m01"] / mm["m00"] + ry0
            dx_n = (mcx - cx) * cos_a + (mcy - cy) * sin_a
            dy_n = -(mcx - cx) * sin_a + (mcy - cy) * cos_a
            r2 = (dx_n / max(rx, 1.0)) ** 2 + (dy_n / max(ry, 1.0)) ** 2
            if r2 < 0.28:
                ring_cands.append((ia, mcx, mcy, circ))

    cx_mid, cy_mid, t_mid = cx, cy, 0.5
    inner_cands = [rc for rc in ring_cands if rc[0] <= outer_area * 0.26]
    if inner_cands:
        best_ic = max(inner_cands, key=lambda rc: rc[3] - 0.20 * (rc[0] / (outer_area * 0.26)))
        cx_in, cy_in = best_ic[1], best_ic[2]
        cv2.circle(vis, (int(round(cx_in)), int(round(cy_in))), 3, (255, 255, 0), 1)
    mid_cands = [rc for rc in ring_cands if outer_area * 0.20 < rc[0] <= outer_area * 0.68]
    if mid_cands:
        best_mc = max(mid_cands, key=lambda rc: rc[3])
        cx_mid, cy_mid = best_mc[1], best_mc[2]
        t_mid = max(0.25, min(0.80, math.sqrt(best_mc[0] / outer_area)))

    color_vals = {"K": -2, "R": -1, "Y": 0, "G": 1, "B": 2}
    ray_seqs: list[tuple[str, ...]] = []
    fixed_rings = int(p.get("ring_model", 0)) == 1
    n_fixed = max(2, min(5, int(p.get("ring_count", 5))))
    ring_votes: list[list[str]] = [[] for _ in range(n_fixed)]
    mid_lo_votes: list[str] = []
    mid_hi_votes: list[str] = []
    n_steps = 40
    edges_dil = cv2.dilate(edges_roi, ctx.graph.get_structuring_element(cv2.MORPH_RECT, 3))

    def _sample_hsv_code(px_f: float, py_f: float, hsv_img: np.ndarray = hsv_med) -> str | None:
        px_r = int(round(px_f)) - rx0
        py_r = int(round(py_f)) - ry0
        if not (0 <= px_r < rw and 0 <= py_r < rh):
            return None
        h_v, s_v, v_v = hsv_img[py_r, px_r]
        if int(v_v) < val_blk:
            return "K"
        if int(s_v) < sat_th:
            return None
        hv = int(h_v)
        if hv < 15 or hv >= 165:
            return "R"
        if hv < 42:
            return "Y"
        if hv < 92:
            return "G"
        if hv < 145:
            return "B"
        return "R"

    def _ray_pt(t_val: float, cx_o: float, cy_o: float, ox: float, oy: float) -> tuple[float, float]:
        if t_val <= t_mid:
            u = t_val / max(t_mid, 1e-4)
            ccx = cx_in + u * (cx_mid - cx_in)
            ccy = cy_in + u * (cy_mid - cy_in)
        else:
            u = (t_val - t_mid) / max(1.0 - t_mid, 1e-4)
            ccx = cx_mid + u * (cx_o - cx_mid)
            ccy = cy_mid + u * (cy_o - cy_mid)
        return ccx + ox * t_val, ccy + oy * t_val

    t_steps = np.linspace(0.86, 0.06, n_steps, dtype=np.float32)
    u_low = t_steps / max(t_mid, 1e-4)
    u_hi = (t_steps - t_mid) / max(1.0 - t_mid, 1e-4)
    is_low = t_steps <= t_mid
    ccx_steps = np.where(is_low, cx_in + u_low * (cx_mid - cx_in), cx_mid + u_hi * (cx - cx_mid))
    ccy_steps = np.where(is_low, cy_in + u_low * (cy_mid - cy_in), cy_mid + u_hi * (cy - cy_mid))

    ths = (2.0 * np.pi / num_rays) * np.arange(num_rays, dtype=np.float32)
    lx_arr = rx * np.cos(ths)
    ly_arr = ry * np.sin(ths)
    off_x_arr = lx_arr * cos_a - ly_arr * sin_a
    off_y_arr = lx_arr * sin_a + ly_arr * cos_a

    px_grid = np.rint(ccx_steps[None, :] + off_x_arr[:, None] * t_steps[None, :]).astype(np.int32) - rx0
    py_grid = np.rint(ccy_steps[None, :] + off_y_arr[:, None] * t_steps[None, :]).astype(np.int32) - ry0
    in_b = (px_grid >= 0) & (px_grid < rw) & (py_grid >= 0) & (py_grid < rh)
    edge_hits = in_b & (edges_dil[np.clip(py_grid, 0, rh - 1), np.clip(px_grid, 0, rw - 1)] > 0)

    for ri in range(num_rays):
        off_x = float(off_x_arr[ri])
        off_y = float(off_y_arr[ri])
        edge_ts: list[float] = [1.0]
        for si in np.flatnonzero(edge_hits[ri]):
            t_cur = float(t_steps[si])
            if edge_ts[-1] - t_cur >= 0.14:
                edge_ts.append(t_cur)
        if edge_ts[-1] > 0.08:
            edge_ts.append(0.0)
        else:
            edge_ts[-1] = 0.0

        sample_ts: list[float] = []
        if fixed_rings:
            # equal-width rings (see ``generate_victim_pbr``): ring k covers t in (1-(k+1)/n, 1-k/n], sample its centre
            for k in range(n_fixed):
                sx_f, sy_f = _ray_pt(1.0 - (k + 0.5) / n_fixed, cx, cy, off_x, off_y)
                code = _sample_hsv_code(sx_f, sy_f)
                if code is not None:
                    ring_votes[k].append(code)
                    cv2.circle(vis, (int(round(sx_f)), int(round(sy_f))), 2, (255, 255, 255), -1)
            if n_fixed == 5:
                # 4-ring decoys have a colour edge at t = 0.50 (inside 5-ring #2): sample unblurred HSV on both sides.
                clo = _sample_hsv_code(*_ray_pt(0.44, cx, cy, off_x, off_y), hsv_img=hsv_roi)
                chi = _sample_hsv_code(*_ray_pt(0.56, cx, cy, off_x, off_y), hsv_img=hsv_roi)
                if clo is not None:
                    mid_lo_votes.append(clo)
                if chi is not None:
                    mid_hi_votes.append(chi)
            continue
        if len(edge_ts) == 2:
            sample_ts.append(0.50)
        else:
            dts = [edge_ts[ei] - edge_ts[ei + 1] for ei in range(len(edge_ts) - 1)]
            is_five_ring = min(dts) < 0.30 or edge_ts[1] >= 0.72
            for ei, dt in enumerate(dts):
                t_hi = edge_ts[ei]
                n_sub = max(1, int(round(dt / 0.20))) if (is_five_ring and dt >= 0.34) else 1
                for k in range(n_sub):
                    sample_ts.append(t_hi - (k + 0.5) * (dt / n_sub))

        seq_list: list[str] = []
        for t_s in sample_ts[:5]:
            sx_f, sy_f = _ray_pt(t_s, cx, cy, off_x, off_y)
            code = _sample_hsv_code(sx_f, sy_f)
            if code is not None:
                seq_list.append(code)
                cv2.circle(vis, (int(round(sx_f)), int(round(sy_f))), 2, (255, 255, 255), -1)

        if seq_list:
            ray_seqs.append(tuple(seq_list))

    partial = False
    if fixed_rings:
        partial = any(len(v) < _min_ring_votes(num_rays) for v in ring_votes)
        if not partial and n_fixed == 5:
            min_split = max(4, (num_rays + 1) // 2)
            if len(mid_lo_votes) >= min_split and len(mid_hi_votes) >= min_split:
                lo_c, lo_n = Counter(mid_lo_votes).most_common(1)[0]
                hi_c, hi_n = Counter(mid_hi_votes).most_common(1)[0]
                if lo_c != hi_c and lo_n >= min_split and hi_n >= min_split:
                    partial = True
        ring_codes = [] if partial else [Counter(v).most_common(1)[0][0] for v in ring_votes]
    else:
        ring_codes = list(Counter(ray_seqs).most_common(1)[0][0]) if ray_seqs else []
    cv2.drawMarker(vis, (int(round(cx_in)), int(round(cy_in))), (255, 255, 0), cv2.MARKER_CROSS, 10, 2)

    total = sum(color_vals.get(c, 0) for c in ring_codes)
    if partial:
        state_lbl = PARTIAL_INFO
    elif not ring_codes:
        state_lbl = "? [empty]"
    elif total == 2:
        state_lbl = "HARMED (2)"
    elif total == 1:
        state_lbl = "STABLE (1)"
    elif total == 0:
        state_lbl = "UNHARMED (0)"
    else:
        state_lbl = f"SUM={total}"

    cv2.ellipse(vis, ((cx, cy), (rx * 2.0, ry * 2.0), math.degrees(ang_rad)), (60, 255, 110), 2)
    cv2.putText(vis, state_lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 120), 2, cv2.LINE_AA)
    node.last_info = PARTIAL_INFO if partial else f"{state_lbl} [{''.join(ring_codes)}]"
    ctx.set_out(node, 0, vis)
    ctx.set_out(node, 1, node.last_info)
    return vis
