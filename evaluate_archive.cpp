/********************************************************************************
  Project: Sport Video Analysis
  Headless evaluator — runs the same MOG2 detection pipeline from
  player_detection.cpp (without any cv::imshow calls) against the
  archive/top_view ground-truth annotations, and reports
  TP / FP / FN / Precision / Recall / F1 / mIoU.
********************************************************************************/
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;

// ─── Detection (mirrors player_detection.cpp, imshow calls removed) ───────────

static cv::Mat maskGreenField(const cv::Mat &hsvFrame)
{
    cv::Mat greenMask, m, fieldMask;
    cv::inRange(hsvFrame, cv::Scalar(40,40,40), cv::Scalar(90,255,255), greenMask);
    cv::Mat k5 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5,5));
    cv::dilate(greenMask, m, k5);
    for (int i = 0; i < 4; ++i) cv::erode(m, m, k5);
    std::vector<std::vector<cv::Point>> fc;
    cv::findContours(m, fc, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    fieldMask = cv::Mat::zeros(greenMask.size(), CV_8UC1);
    for (auto &c : fc)
        if (cv::contourArea(c) > 1000.0)
            cv::drawContours(fieldMask, std::vector<std::vector<cv::Point>>{c}, 0, 255, cv::FILLED);
    return fieldMask;
}

static cv::Mat maskGreenPlayers(const cv::Mat &fieldBgr)
{
    cv::Mat hsv;
    cv::cvtColor(fieldBgr, hsv, cv::COLOR_BGR2HSV);
    cv::Mat green, black, shadow, excl;
    cv::inRange(hsv, cv::Scalar(40,40,40),   cv::Scalar(90,255,255), green);
    cv::inRange(hsv, cv::Scalar(0,0,0),      cv::Scalar(180,255,50), shadow);
    cv::inRange(hsv, cv::Scalar(0,0,0),      cv::Scalar(10,10,10),   black);
    cv::bitwise_or(green, black, excl);
    cv::bitwise_or(excl, shadow, excl);
    cv::bitwise_not(excl, excl);
    int r = 5;
    cv::Mat dk = cv::getStructuringElement(cv::MORPH_RECT,
                     cv::Size(2*r+1,2*r+1), cv::Point(r,r));
    cv::dilate(excl, excl, dk);
    return excl;
}

static std::vector<cv::Rect> mergeOverlapping(const std::vector<cv::Rect> &in)
{
    std::vector<cv::Rect> merged;
    std::vector<bool> consumed(in.size(), false);
    for (size_t i = 0; i < in.size(); ++i) {
        if (consumed[i]) continue;
        cv::Rect cur = in[i];
        bool changed;
        do {
            changed = false;
            for (size_t j = 0; j < in.size(); ++j) {
                if (i == j || consumed[j]) continue;
                bool ov = (cur & in[j]).area() > 0
                    || cur.contains(in[j].tl())
                    || cur.contains(in[j].br())
                    || in[j].contains(cur.tl())
                    || in[j].contains(cur.br());
                if (ov) { cur = cur | in[j]; consumed[j] = true; changed = true; }
            }
        } while (changed);
        merged.push_back(cur);
        consumed[i] = true;
    }
    std::vector<cv::Rect> out;
    for (size_t i = 0; i < merged.size(); ++i) {
        bool inside = false;
        for (size_t j = 0; j < merged.size(); ++j) {
            if (i == j) continue;
            if (merged[j].contains(merged[i].tl()) && merged[j].contains(merged[i].br()))
                { inside = true; break; }
        }
        if (!inside) out.push_back(merged[i]);
    }
    return out;
}

static std::vector<cv::Rect> detectPlayers(const cv::Mat &frame,
                                            cv::Ptr<cv::BackgroundSubtractor> &bgSub)
{
    cv::Mat fgMask, hsv, fieldMask, fieldBgr, playerMask, combined;
    bgSub->apply(frame, fgMask, 0.01);
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    fieldMask   = maskGreenField(hsv);
    fieldBgr    = cv::Mat::zeros(frame.size(), frame.type());
    frame.copyTo(fieldBgr, fieldMask);
    playerMask  = maskGreenPlayers(fieldBgr);
    cv::bitwise_and(fgMask, playerMask, combined);
    cv::bitwise_and(combined, fieldMask,  combined);
    cv::Mat openK = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5,5));
    cv::morphologyEx(combined, combined, cv::MORPH_OPEN, openK);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(combined, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> boxes;
    for (auto &c : contours) {
        if (cv::contourArea(c) < 30) continue;
        cv::Rect b = cv::boundingRect(c);
        if (b.width < 10 || b.height < 20 || b.width > 100 || b.height > 200) continue;
        if (b.height < b.width) continue;
        boxes.push_back(b);
    }
    return mergeOverlapping(boxes);
}

// ─── Annotation parser (archive/top_view/annotations/*.csv) ───────────────────
// Format (rows):
//   0: TeamID,  0,0,0,0, 0,0,0,0, ..., 1,1,..., BALL,BALL,BALL,BALL
//   1: PlayerID, 0,0,0,0, 1,1,1,1, ...
//   2: Attributes, bb_height,bb_left,bb_top,bb_width, (repeated)
//   3: frame label row (mostly empty)
//   4+: frame_id, bb_height,bb_left,bb_top,bb_width, ...
//
// We exclude BALL columns (last 4 columns) — only players relevant for detection.

static inline void stripCR(std::string &s)
{ if (!s.empty() && s.back()=='\r') s.pop_back(); }

static inline std::vector<std::string> splitCSV(const std::string &line)
{
    std::vector<std::string> out;
    std::stringstream ss(line); std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t a = tok.find_first_not_of(" \t");
        size_t b = tok.find_last_not_of(" \t");
        out.push_back(a == std::string::npos ? "" : tok.substr(a, b-a+1));
    }
    return out;
}

// Returns frame→list-of-(x1,y1,x2,y2).
// Frames are 1-based in the CSV.
static std::map<int, std::vector<cv::Rect2d>> loadAnnotation(const std::string &path)
{
    std::ifstream f(path);
    std::map<int, std::vector<cv::Rect2d>> out;
    if (!f.is_open()) return out;

    std::vector<std::string> rows[4];
    std::string line;
    int headerCount = 0;

    // read first 4 header rows
    while (headerCount < 4 && std::getline(f, line)) {
        stripCR(line);
        rows[headerCount++] = splitCSV(line);
    }
    if (headerCount < 4) return out;

    // Parse TeamID row to find BALL columns so we can skip them.
    // rows[0][0]="TeamID", rows[0][1..] = team labels
    const auto &teamRow = rows[0];
    // Each data column group is 4 wide; first data col index = 1.
    // Find number of non-BALL player groups.
    int nGroups = (int)(teamRow.size() - 1) / 4; // total groups including BALL
    int nPlayerGroups = 0;
    for (int g = 0; g < nGroups; ++g) {
        int col = 1 + g*4;
        if (col < (int)teamRow.size() && teamRow[col] != "BALL")
            ++nPlayerGroups;
        // BALL groups appear at the end — stop at first BALL
        else if (col < (int)teamRow.size() && teamRow[col] == "BALL")
            break;
    }
    if (nPlayerGroups == 0) nPlayerGroups = nGroups; // fallback: use all

    while (std::getline(f, line)) {
        stripCR(line);
        if (line.empty()) continue;
        auto t = splitCSV(line);
        if (t.empty()) continue;
        int frameId;
        try { frameId = (int)std::stod(t[0]); } catch (...) { continue; }

        std::vector<cv::Rect2d> boxes;
        for (int g = 0; g < nPlayerGroups; ++g) {
            int base = 1 + g*4;
            if (base + 3 >= (int)t.size()) break;
            double bh, bl, bt, bw;
            try {
                bh = std::stod(t[base]);
                bl = std::stod(t[base+1]);
                bt = std::stod(t[base+2]);
                bw = std::stod(t[base+3]);
            } catch (...) { continue; }
            if (bh <= 0 || bw <= 0) continue;
            boxes.push_back({bl, bt, bw, bh}); // x,y,w,h
        }
        out[frameId] = boxes;
    }
    return out;
}

// ─── IoU ──────────────────────────────────────────────────────────────────────
static double iou(const cv::Rect2d &a, const cv::Rect2d &b)
{
    cv::Rect2d inter = a & b;
    double ia = inter.area(), ua = a.area() + b.area() - ia;
    return ua > 0 ? ia / ua : 0.0;
}

// ─── Progress bar (printed to stderr so stdout stays clean) ───────────────────
static void printBar(int cur, int total, const std::string &label, int barWidth = 40)
{
    double frac = total > 0 ? (double)cur / total : 0.0;
    int filled = (int)(frac * barWidth);
    std::string bar(filled, '=');
    if (filled < barWidth) { bar += '>'; bar += std::string(barWidth - filled - 1, ' '); }
    std::fprintf(stderr, "\r  [%-*s] %3d%% %s",
                 barWidth, bar.c_str(), (int)(frac * 100), label.c_str());
    std::fflush(stderr);
}

// ─── main ─────────────────────────────────────────────────────────────────────
int main()
{
    const double IOU_THR = 0.5;
    const std::string VIDEOS_DIR = "archive/top_view/videos";
    const std::string ANNOT_DIR  = "archive/top_view/annotations";

    std::vector<fs::path> videos;
    for (auto &e : fs::directory_iterator(VIDEOS_DIR))
        if (e.path().extension() == ".mp4")
            videos.push_back(e.path());
    std::sort(videos.begin(), videos.end());

    if (videos.empty()) {
        std::cerr << "No videos found in " << VIDEOS_DIR << "\n";
        return 1;
    }

    long total_TP=0, total_FP=0, total_FN=0;
    std::vector<double> all_ious;

    int n = (int)videos.size();
    std::cerr << "Evaluating " << n << " clips...\n";

    for (int vi = 0; vi < n; ++vi) {
        auto &vp = videos[vi];
        std::string stem = vp.stem().string();
        std::string annotPath = ANNOT_DIR + "/" + stem + ".csv";

        // Overall video progress header
        std::fprintf(stderr, "\nVideo %d/%d  %s\n", vi+1, n, stem.c_str());

        // Check annotation exists
        if (!fs::exists(annotPath)) {
            std::cout << "[" << (vi+1) << "/" << n << "] " << stem
                      << " SKIP (no annotation)\n";
            continue;
        }

        auto gt = loadAnnotation(annotPath);
        if (gt.empty()) {
            std::cout << "[" << (vi+1) << "/" << n << "] " << stem
                      << " SKIP (empty annotation)\n";
            continue;
        }

        cv::VideoCapture cap(vp.string());
        if (!cap.isOpened()) {
            std::cerr << "[" << (vi+1) << "/" << n << "] " << stem
                      << " WARN: cannot open video\n";
            continue;
        }

        int totalFrames = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
        if (totalFrames <= 0) totalFrames = 1; // guard against unknown length

        cv::Ptr<cv::BackgroundSubtractor> bgSub =
            cv::createBackgroundSubtractorMOG2(500, 16, false);

        long TP=0, FP=0, FN=0;
        std::vector<double> clip_ious;
        cv::Mat frame;
        int frameIdx = 0; // 1-based to match annotation

        while (cap.read(frame)) {
            ++frameIdx; // annotation is 1-based

            // Per-frame progress bar (every 10 frames to keep it responsive)
            if (frameIdx % 10 == 0 || frameIdx == 1) {
                std::string lbl = "frame " + std::to_string(frameIdx)
                                + "/" + std::to_string(totalFrames);
                printBar(frameIdx, totalFrames, lbl);
            }

            auto preds_rect = detectPlayers(frame, bgSub);

            // Convert detections to Rect2d (x,y,w,h)
            std::vector<cv::Rect2d> preds;
            for (auto &r : preds_rect)
                preds.push_back({(double)r.x,(double)r.y,(double)r.width,(double)r.height});

            auto it = gt.find(frameIdx);
            std::vector<cv::Rect2d> gts = (it != gt.end()) ? it->second : std::vector<cv::Rect2d>{};

            std::vector<bool> used(gts.size(), false);
            for (auto &pb : preds) {
                double best = 0.0; int bestJ = -1;
                for (int j = 0; j < (int)gts.size(); ++j) {
                    if (used[j]) continue;
                    double v = iou(pb, gts[j]);
                    if (v > best) { best = v; bestJ = j; }
                }
                if (best >= IOU_THR) {
                    ++TP; used[bestJ] = true; clip_ious.push_back(best);
                } else {
                    ++FP;
                }
            }
            for (int j = 0; j < (int)gts.size(); ++j)
                if (!used[j]) ++FN;
        }
        // Complete the bar for this clip
        { std::string lbl = "frame " + std::to_string(frameIdx) + "/" + std::to_string(totalFrames);
          printBar(totalFrames, totalFrames, lbl); }
        std::fprintf(stderr, "\n");

        cap.release();

        total_TP += TP; total_FP += FP; total_FN += FN;
        all_ious.insert(all_ious.end(), clip_ious.begin(), clip_ious.end());

        double p = (TP+FP)>0 ? (double)TP/(TP+FP) : 0.0;
        double r = (TP+FN)>0 ? (double)TP/(TP+FN) : 0.0;
        std::cout << "[" << (vi+1) << "/" << n << "] " << stem
                  << "  TP=" << TP << " FP=" << FP << " FN=" << FN
                  << "  P=" << std::fixed << std::setprecision(3) << p
                  << " R=" << r << "\n";
        std::cout.flush();

        // Overall progress bar across all videos
        std::fprintf(stderr, "Overall: ");
        printBar(vi+1, n, std::to_string(vi+1) + "/" + std::to_string(n) + " videos done");
        std::fprintf(stderr, "\n");
    }

    double precision = (total_TP+total_FP)>0 ? (double)total_TP/(total_TP+total_FP) : 0.0;
    double recall    = (total_TP+total_FN)>0 ? (double)total_TP/(total_TP+total_FN) : 0.0;
    double f1        = (precision+recall)>0  ? 2*precision*recall/(precision+recall)  : 0.0;
    double miou      = all_ious.empty() ? 0.0
        : std::accumulate(all_ious.begin(), all_ious.end(), 0.0) / all_ious.size();

    std::cout << "\n==================================================\n";
    std::cout << "OVERALL RESULTS  (IoU threshold = " << IOU_THR << ")\n";
    std::cout << "==================================================\n";
    std::cout << "True Positives  (TP) : " << total_TP << "\n";
    std::cout << "False Positives (FP) : " << total_FP << "\n";
    std::cout << "False Negatives (FN) : " << total_FN << "\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Precision            : " << precision << "\n";
    std::cout << "Recall               : " << recall    << "\n";
    std::cout << "F1-score             : " << f1        << "\n";
    std::cout << "mIoU                 : " << miou      << "\n";
    return 0;
}
