// Fast C++20 Raspberry Pi CM5 Camera Capture + Vision Pipeline + HTTP Streamer
// Modes:
//   --mode json   : Zero-JPEG overhead; serves /result.json & /stream.json (NDJSON)
//   --mode image  : Serves annotated /stream.mjpg & /frame.jpg
//   --mode both   : Serves both /stream.mjpg and /result.json + /stream.json
//
// Compile on CM5:
//   g++ -std=c++20 -O3 -march=native -pthread rcj_vision_stream.cpp $(pkg-config --cflags --libs opencv4) -o rcj_vision_stream

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "pipeline.hpp"

namespace {

std::atomic<bool> g_running{true};
void on_sig(int) { g_running = false; }

enum class StreamMode { JSON = 0, IMAGE = 1, BOTH = 2 };

struct SharedState {
    std::mutex frame_mtx;
    std::condition_variable frame_cv;
    cv::Mat latest_bgr;
    uint64_t frame_seq = 0;

    std::mutex out_mtx;
    std::condition_variable out_cv;
    std::string latest_json = R"({"ok":false})";
    std::shared_ptr<const std::vector<uchar>> latest_jpeg;
    uint64_t out_seq = 0;

    std::atomic<int> mode{static_cast<int>(StreamMode::BOTH)};
    std::atomic<int> image_clients{0};
    std::atomic<int> active_clients{0};
    std::atomic<int> jpeg_quality{80};
};

struct ImageClientGuard {
    std::atomic<int>& cnt;
    explicit ImageClientGuard(std::atomic<int>& c) : cnt(c) { cnt.fetch_add(1, std::memory_order_relaxed); }
    ~ImageClientGuard() { cnt.fetch_sub(1, std::memory_order_relaxed); }
};

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n' || c == '\r' || c == '\t') o += ' ';
        else if (c >= 0x20) o += static_cast<char>(c);
    }
    return o;
}

cv::VideoCapture open_cm5_camera(int cam_idx, int w, int h, int fps, bool use_libcamera) {
    if (use_libcamera) {
        std::ostringstream gst;
        gst << "libcamerasrc ! video/x-raw,width=" << w << ",height=" << h
            << ",framerate=" << fps << "/1,format=BGR ! appsink drop=1 max-buffers=1 sync=false";
        cv::VideoCapture cap(gst.str(), cv::CAP_GSTREAMER);
        if (cap.isOpened()) return cap;
        std::ostringstream gst_conv;
        gst_conv << "libcamerasrc ! video/x-raw,width=" << w << ",height=" << h
                 << ",framerate=" << fps << "/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1 sync=false";
        cap.open(gst_conv.str(), cv::CAP_GSTREAMER);
        if (cap.isOpened()) return cap;
    }
    cv::VideoCapture cap(cam_idx, cv::CAP_V4L2);
    if (cap.isOpened()) {
        cap.set(cv::CAP_PROP_FRAME_WIDTH, w);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, h);
        cap.set(cv::CAP_PROP_FPS, fps);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    }
    return cap;
}

void capture_loop(SharedState& st, int cam_idx, int w, int h, int fps, bool use_libcamera) {
    cv::VideoCapture cap = open_cm5_camera(cam_idx, w, h, fps, use_libcamera);
    if (!cap.isOpened()) {
        std::cerr << "[cm5] Failed to open camera " << cam_idx << "\n";
        g_running = false;
        st.frame_cv.notify_all();
        return;
    }
    std::cout << "[cm5] Camera opened (" << w << "x" << h << " @ " << fps << "fps)\n";
    cv::Mat grab;
    while (g_running) {
        if (!cap.read(grab) || grab.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(st.frame_mtx);
            grab.copyTo(st.latest_bgr);
            st.frame_seq++;
        }
        st.frame_cv.notify_one();
    }
}

void vision_loop(SharedState& st) {
    uint64_t last_seq = 0;
    double fps_smooth = 0.0;
    auto prev_t = std::chrono::steady_clock::now();
    std::vector<int> jpg_params = {cv::IMWRITE_JPEG_QUALITY, 80};

    while (g_running) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lk(st.frame_mtx);
            st.frame_cv.wait(lk, [&] { return !g_running || st.frame_seq != last_seq; });
            if (!g_running) break;
            frame = st.latest_bgr.clone();
            last_seq = st.frame_seq;
        }

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - prev_t).count();
        prev_t = now;
        if (dt > 1e-4) fps_smooth = fps_smooth == 0.0 ? (1.0 / dt) : (fps_smooth * 0.9 + (1.0 / dt) * 0.1);

        rcj_vision::PipelineResult res = rcj_vision::run_vision_pipeline_ex(frame);

        std::ostringstream js;
        js.setf(std::ios::fixed);
        js.precision(2);
        js << "{\"ok\":true,\"seq\":" << last_seq
           << ",\"has_victim\":" << (res.has_victim ? "true" : "false")
           << ",\"cnn\":\"" << json_escape(res.cnn_label) << "\""
           << ",\"cog\":\"" << json_escape(res.cog_result) << "\""
           << ",\"proc_ms\":" << res.infer_ms
           << ",\"fps\":" << fps_smooth << "}";

        std::shared_ptr<const std::vector<uchar>> jpg_ptr;
        int m = st.mode.load();
        if ((m == static_cast<int>(StreamMode::IMAGE) || m == static_cast<int>(StreamMode::BOTH)) &&
            st.image_clients.load() > 0 && !res.annotated.empty()) {
            std::vector<uchar> jpg;
            jpg_params[1] = st.jpeg_quality.load();
            cv::imencode(".jpg", res.annotated, jpg, jpg_params);
            jpg_ptr = std::make_shared<const std::vector<uchar>>(std::move(jpg));
        }

        {
            std::lock_guard<std::mutex> lk(st.out_mtx);
            st.latest_json = js.str();
            if (m == static_cast<int>(StreamMode::JSON)) st.latest_jpeg.reset();
            else if (jpg_ptr) st.latest_jpeg = std::move(jpg_ptr);
            st.out_seq++;
        }
        st.out_cv.notify_all();
    }
}

bool send_all(int fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

void handle_client(int cfd, SharedState& st) {
    char buf[2048];
    ssize_t n = ::recv(cfd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) {
        ::close(cfd);
        return;
    }
    buf[n] = '\0';
    std::string req(buf);

    auto send_http = [&](const std::string& ctype, const std::string& body) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\nContent-Type: " << ctype
            << "\r\nContent-Length: " << body.size()
            << "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        std::string hs = hdr.str();
        send_all(cfd, hs.data(), hs.size());
        send_all(cfd, body.data(), body.size());
    };

    if (req.find("GET /config") == 0) {
        if (req.find("mode=json") != std::string::npos) st.mode = static_cast<int>(StreamMode::JSON);
        else if (req.find("mode=image") != std::string::npos) st.mode = static_cast<int>(StreamMode::IMAGE);
        else if (req.find("mode=both") != std::string::npos) st.mode = static_cast<int>(StreamMode::BOTH);
        send_http("application/json", R"({"ok":true,"mode":)" + std::to_string(st.mode.load()) + "}");
    } else if (req.find("GET /result.json") == 0) {
        std::string js;
        {
            std::lock_guard<std::mutex> lk(st.out_mtx);
            js = st.latest_json;
        }
        send_http("application/json", js);
    } else if (req.find("GET /stream.json") == 0) {
        const std::string hdr =
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        send_all(cfd, hdr.data(), hdr.size());
        uint64_t seen = 0;
        while (g_running) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(st.out_mtx);
                st.out_cv.wait(lk, [&] { return !g_running || st.out_seq != seen; });
                if (!g_running) break;
                seen = st.out_seq;
                line = st.latest_json + "\n";
            }
            if (!send_all(cfd, line.data(), line.size())) break;
        }
    } else if (req.find("GET /frame.jpg") == 0) {
        ImageClientGuard ig(st.image_clients);
        std::shared_ptr<const std::vector<uchar>> jpg;
        {
            std::unique_lock<std::mutex> lk(st.out_mtx);
            uint64_t seen = st.out_seq;
            st.out_cv.wait_for(lk, std::chrono::milliseconds(200), [&] {
                return !g_running || (st.out_seq != seen && st.latest_jpeg && !st.latest_jpeg->empty());
            });
            jpg = st.latest_jpeg;
        }
        if (!jpg || jpg->empty()) {
            const std::string err = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            send_all(cfd, err.data(), err.size());
        } else {
            std::ostringstream hdr;
            hdr << "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: " << jpg->size()
                << "\r\nConnection: close\r\n\r\n";
            std::string hs = hdr.str();
            send_all(cfd, hs.data(), hs.size());
            send_all(cfd, jpg->data(), jpg->size());
        }
    } else if (req.find("GET /stream.mjpg") == 0) {
        ImageClientGuard ig(st.image_clients);
        const std::string hdr =
            "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if (send_all(cfd, hdr.data(), hdr.size())) {
            uint64_t seen = 0;
            while (g_running) {
                std::shared_ptr<const std::vector<uchar>> jpg;
                {
                    std::unique_lock<std::mutex> lk(st.out_mtx);
                    st.out_cv.wait(lk, [&] { return !g_running || (st.out_seq != seen && st.latest_jpeg && !st.latest_jpeg->empty()); });
                    if (!g_running) break;
                    seen = st.out_seq;
                    jpg = st.latest_jpeg;
                }
                std::ostringstream part;
                part << "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " << jpg->size() << "\r\n\r\n";
                std::string ps = part.str();
                if (!send_all(cfd, ps.data(), ps.size()) || !send_all(cfd, jpg->data(), jpg->size()) ||
                    !send_all(cfd, "\r\n", 2)) {
                    break;
                }
            }
        }
    } else {
        send_http("application/json", R"({"endpoints":["/result.json","/stream.json","/frame.jpg","/stream.mjpg","/config?mode=json|image|both"]})");
    }
    ::close(cfd);
}

}  // namespace

int main(int argc, char** argv) {
    struct sigaction sa{};
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    int cam_idx = 0, w = 640, h = 480, fps = 60, port = 8090, jpg_q = 80;
    bool use_libcamera = true;
    StreamMode mode = StreamMode::BOTH;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        try {
            if (a == "--v4l2") { use_libcamera = false; }
            else if (i + 1 < argc) {
                if (a == "--cam") cam_idx = std::stoi(argv[++i]);
                else if (a == "--width" || a == "--w") w = std::max(64, std::stoi(argv[++i]));
                else if (a == "--height" || a == "--h") h = std::max(64, std::stoi(argv[++i]));
                else if (a == "--fps") fps = std::clamp(std::stoi(argv[++i]), 1, 120);
                else if (a == "--port") port = std::clamp(std::stoi(argv[++i]), 1, 65535);
                else if (a == "--quality") jpg_q = std::clamp(std::stoi(argv[++i]), 10, 100);
                else if (a == "--mode") {
                    std::string m = argv[++i];
                    if (m == "json") mode = StreamMode::JSON;
                    else if (m == "image") mode = StreamMode::IMAGE;
                    else mode = StreamMode::BOTH;
                }
            }
        } catch (const std::exception&) {
            std::cerr << "[cm5] Invalid argument near: " << a << "\n";
            return 2;
        }
    }

    SharedState st;
    st.mode = static_cast<int>(mode);
    st.jpeg_quality = jpg_q;

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return 1;
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(sfd, 16) != 0) {
        std::cerr << "[cm5] Failed to listen on port " << port << "\n";
        ::close(sfd);
        return 1;
    }

    std::thread cap_thr(capture_loop, std::ref(st), cam_idx, w, h, fps, use_libcamera);
    std::thread vis_thr(vision_loop, std::ref(st));
    std::cout << "[cm5] Streaming on http://0.0.0.0:" << port
              << " (/result.json, /stream.json, /frame.jpg, /stream.mjpg)\n";

    struct ClientThread {
        std::thread thr;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<ClientThread> client_threads;
    auto reap_clients = [&client_threads]() {
        for (auto it = client_threads.begin(); it != client_threads.end();) {
            if (it->done->load(std::memory_order_acquire)) {
                if (it->thr.joinable()) it->thr.join();
                it = client_threads.erase(it);
            } else {
                ++it;
            }
        }
    };

    while (g_running) {
        reap_clients();
        pollfd pfd{sfd, POLLIN, 0};
        if (::poll(&pfd, 1, 200) <= 0) continue;
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        if (st.active_clients.load() >= 32) { ::close(cfd); continue; }
        timeval tv_r{2, 0}, tv_s{3, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv_r, sizeof(tv_r));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv_s, sizeof(tv_s));
        int nd = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        st.active_clients.fetch_add(1, std::memory_order_relaxed);
        auto done = std::make_shared<std::atomic<bool>>(false);
        client_threads.push_back(ClientThread{
            std::thread([cfd, &st, done]() {
                handle_client(cfd, st);
                st.active_clients.fetch_sub(1, std::memory_order_relaxed);
                done->store(true, std::memory_order_release);
            }),
            done,
        });
    }

    ::close(sfd);
    st.frame_cv.notify_all();
    st.out_cv.notify_all();
    cap_thr.join();
    vis_thr.join();
    for (auto& c : client_threads) {
        if (c.thr.joinable()) c.thr.join();
    }
    return 0;
}
