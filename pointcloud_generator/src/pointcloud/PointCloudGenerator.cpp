#include "recording/Mcap.hpp"
#include <vk_sdk/Sdk.hpp>
#include <vk_sdk/capnp/pointcloud.capnp.h>
#include <vk_sdk/Utilities.hpp>
#include <vk_sdk/Receivers.hpp>
#include <vk_sdk/VisualKit.hpp>
#include <fstream>
#include <sstream>
#include <vk_sdk/DisparityToPointCloud.hpp>
#include <map> 
#include <deque> 
#include <mutex> 
#include <optional> 
#include <numeric> 

#include <Eigen/Dense>
#include <mcap/reader.hpp>
#include <opencv2/opencv.hpp>
#include <tbb/concurrent_queue.h>
#include <open3d/Open3D.h>
#include <CLI/CLI.hpp>
#include <ecal/ecal.h>

#include <iostream>
#include <iomanip> 
#include <memory>
#include <csignal>
#include <filesystem>
#include <thread>
#include <chrono> 
#include <algorithm>
#include <cstring> 

#include "cereal/archives/json.hpp"
#include "cereal/types/map.hpp"

// ===================== Part 1: 结构体定义 =====================
struct ProgramArgs {
    std::string inputFile = "";
    std::string outputDir;
    bool store_clouds = false;
    bool publish_clouds = false;
    std::string config_file = "";
    std::string output_topic = "";
    std::string poseFile = ""; 
    double manualOffset = 0.0;
    double playbackRate = 1.0;
    std::string deviceVersion;
    
    std::string input_cloud_topic = "";
    bool store_disparity = false;
    bool store_images = false;
    bool store_cumulative = false;
    int z_color_period = 0;
    std::string disparity_suffix = "disparity";
    std::optional<uint64_t> startTime;
    std::optional<uint64_t> endTime;
};

struct PointCloudGeneratorParams {
    int disparityOffset = 0;
    float maxDepth = 4.5; 
    bool preVoxelDownsample = true;
    float preVoxelSize = 0.03; 
    bool voxelDownsample = true;
    float voxelSize = 0.03;
    int sorNeighbors = 20;
    float sorStddev = 0.8; 
    int accumulateInterval = 2; // 默认建议值
    bool radiusOutlierRemoval = true; 
    int rorPoints = 6;                
    double rorRadius = 0.10;          
    bool remove_statistical_outlier = true;
    bool omit_left = false;
    bool omit_right = false;
    bool uniformDownsample = false;
    int uniformDownsamplePoints = 0;
    int skipInterval = 1;
    bool remove_ground = false;
    bool compressed = false;
    int chunkSize = 0;

    template <class Archive>
    void serialize(Archive &ar) {
        ar(cereal::make_nvp("pre_voxel_downsample", preVoxelDownsample),
           cereal::make_nvp("pre_voxel_size", preVoxelSize),
           cereal::make_nvp("voxel_downsample", voxelDownsample),
           cereal::make_nvp("voxel_size", voxelSize),
           cereal::make_nvp("sor_neighbors", sorNeighbors),
           cereal::make_nvp("sor_stddev", sorStddev),
           cereal::make_nvp("accumulate_interval", accumulateInterval),
           cereal::make_nvp("radius_outlier_removal", radiusOutlierRemoval),
           cereal::make_nvp("ror_points", rorPoints),
           cereal::make_nvp("ror_radius", rorRadius),
           cereal::make_nvp("disparity_offset", disparityOffset),
           cereal::make_nvp("max_depth", maxDepth),
           cereal::make_nvp("remove_statistical_outlier", remove_statistical_outlier),
           cereal::make_nvp("omit_left", omit_left),
           cereal::make_nvp("omit_right", omit_right));
    }
};

using ImageQueue = tbb::concurrent_bounded_queue<vkc::Shared<vkc::Image>>;
using DisparityQueue = tbb::concurrent_bounded_queue<vkc::Shared<vkc::Disparity>>;

// ===================== Part 2: 辅助函数与类 =====================
void loggingProblem(const mcap::Status &status) {
    vkc::log(vkc::LogLevel::WARN, status.message);
}

static Eigen::Isometry3d eCALSe3toEigen(vkc::Se3::Reader reader) {
    Eigen::Vector3d p(reader.getPosition().getX(), reader.getPosition().getY(), reader.getPosition().getZ());
    Eigen::Quaterniond q(reader.getOrientation().getW(), reader.getOrientation().getX(), reader.getOrientation().getY(), reader.getOrientation().getZ());
    return Eigen::Isometry3d(Eigen::Translation3d(p) * q.normalized());
}

class PointCloudAccumulator {
public:
    PointCloudAccumulator(const std::string &output_dir, bool publish, const std::string &topic, std::unique_ptr<vkc::Receiver<vkc::PointCloud>> rx) 
        : publish_clouds(publish), publish_topic(topic), receiver(std::move(rx)) {}

    void process(std::shared_ptr<open3d::geometry::PointCloud> cloud, vkc::Header::Reader header) {
        if (publish_clouds && receiver && !cloud->IsEmpty()) {
            bool has_valid_colors = cloud->HasColors() && (cloud->colors_.size() == cloud->points_.size());
            auto mmb = std::make_unique<capnp::MallocMessageBuilder>();
            vkc::PointCloud::Builder msg = mmb->getRoot<vkc::PointCloud>();
            int n = cloud->points_.size();
            msg.setPointStride(16);
            msg.initPoints(n * 16);
            unsigned char *ptr = msg.getPoints().asBytes().begin();
            for (int i=0; i<n; ++i) {
                float *p = reinterpret_cast<float*>(ptr);
                p[0] = cloud->points_[i].x(); p[1] = cloud->points_[i].y(); p[2] = cloud->points_[i].z();
                ptr[12] = (uint8_t)(cloud->colors_[i].x()*255); 
                ptr[13] = (uint8_t)(cloud->colors_[i].y()*255); 
                ptr[14] = (uint8_t)(cloud->colors_[i].z()*255); 
                ptr[15] = 0;
                ptr += 16;
            }
            msg.setHeader(header);
            receiver->handle(publish_topic, vkc::Message(vkc::Shared<vkc::PointCloud>(std::move(mmb))));
        }
    }
private:
    bool publish_clouds;
    std::string publish_topic;
    std::unique_ptr<vkc::Receiver<vkc::PointCloud>> receiver;
};

// ===================== Part 3: PointCloudGenerator 核心类 =====================
class PointCloudGenerator {
public:
    PointCloudGenerator(
        vkc::PointCloudParams pcParams,
        std::string outputDir,
        bool store_clouds,
        PointCloudGeneratorParams genParams,
        std::shared_ptr<PointCloudAccumulator> accumulator,
        double manualOffset) 
        : pcParams(pcParams), pointCloudDirPath(outputDir),
          store_clouds(store_clouds), genParams(genParams), accumulator(accumulator), manualOffset(manualOffset)
    {
        leftImgQ = std::make_shared<ImageQueue>(); leftImgQ->set_capacity(200);
        leftDispQ = std::make_shared<DisparityQueue>(); leftDispQ->set_capacity(200);
        submap_cloud_ = std::make_shared<open3d::geometry::PointCloud>();
        if (!std::filesystem::exists(outputDir)) std::filesystem::create_directory(outputDir);
        std::cout << "[Config] PointCloudGenerator Initialized." << std::endl;
    }

    auto getLeftImgQ() { return leftImgQ; }
    auto getLeftDispQ() { return leftDispQ; }

    void loadOptimizedPoses(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) return;
        optimized_poses_.clear();
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::replace(line.begin(), line.end(), ',', ' ');
            std::stringstream ss(line);
            std::string ts_str; 
            double tx, ty, tz, qx, qy, qz, qw;
            if (ss >> ts_str >> tx >> ty >> tz >> qx >> qy >> qz >> qw) {
                optimized_poses_[std::stod(ts_str)] = Eigen::Isometry3d(Eigen::Translation3d(tx, ty, tz) * Eigen::Quaterniond(qw, qx, qy, qz));
            }
        }
        std::cout << "[INFO] Loaded " << optimized_poses_.size() << " poses." << std::endl;
    }

    void processStereoStream() {
        std::deque<vkc::Shared<vkc::Image>> lImgBuf;
        std::deque<vkc::Shared<vkc::Disparity>> lDispBuf;

        // ----------------- ADD: 新增锚点变量 -----------------
        Eigen::Isometry3d T_w_anchor = Eigen::Isometry3d::Identity();
        bool has_anchor = false;
        // ----------------------------------------------------

        int frameCount = 0;
        int submapCount = 0;
        std::vector<double> submapTimes;
        bool first_frame = true;
        
        double auto_offset = 0.0;
        bool time_aligned = false;

        Eigen::Isometry3d last_valid_pose = Eigen::Isometry3d::Identity();
        double last_valid_time = 0.0;
        bool has_valid_init = false;

        // 诊断数据缓存
        Eigen::Isometry3d prev_raw_pose = Eigen::Isometry3d::Identity();
        bool first_raw = true;

        std::cout << "[INFO] Processing started (Gate v>1.0, w>60, Tol=40ms)..." << std::endl;

        while (true) {
            vkc::Shared<vkc::Image> i; while(leftImgQ->try_pop(i)) lImgBuf.push_back(i);
            vkc::Shared<vkc::Disparity> d; while(leftDispQ->try_pop(d)) lDispBuf.push_back(d);

            if (lImgBuf.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
            
            auto currLImg = lImgBuf.front();
            auto imgHeader = currLImg.reader().getHeader();
            uint64_t target_ns = imgHeader.getStampMonotonic(); 
            double target_sec = target_ns * 1e-9;
            
            // 自动对齐逻辑
            if (!time_aligned && !optimized_poses_.empty()) {
                double first_pose_t = optimized_poses_.begin()->first;
                auto_offset = first_pose_t - target_sec;
                std::cout << "[AUTO-ALIGN] Offset: " << auto_offset << "s" << std::endl;
                time_aligned = true;
            }

            // 放宽对齐容差到 40ms
            auto currLDispOpt = findAndConsumeNearest(lDispBuf, target_ns, 40000000); 
            if (!currLDispOpt) {
                if (lImgBuf.size() > 50) lImgBuf.pop_front(); 
                continue; 
            }
            auto currLDisp = *currLDispOpt;
            lImgBuf.pop_front(); 

            double query_time = target_sec + manualOffset + auto_offset;
            Eigen::Isometry3d T_world_body; 
            
            if (!getOptimizedPose(query_time, T_world_body)) continue; 

            // --- 诊断逻辑 ---
            if (first_raw) {
                prev_raw_pose = T_world_body;
                first_raw = false;
            } else {
                double dt_raw = (T_world_body.translation() - prev_raw_pose.translation()).norm();
                double da_raw = Eigen::AngleAxisd(prev_raw_pose.linear().inverse() * T_world_body.linear()).angle();
                stat_trans_deltas.push_back(dt_raw * 1000.0);
                stat_rot_deltas.push_back(da_raw * 57.2958);
                prev_raw_pose = T_world_body;
            }
            if (frameCount > 0 && frameCount % 100 == 0) printDiagnostics(frameCount);

            if (T_world_body.translation().norm() > 10000.0) continue;

            if (first_frame) {
                last_keyframe_pose = T_world_body;
                last_valid_pose = T_world_body;
                last_valid_time = query_time;
                has_valid_init = true;
                first_frame = false;
                std::cout << "[SUCCESS] First frame matched at t=" << std::fixed << std::setprecision(6) << query_time << std::endl;
            } 

            // --- 熔断 Gate 逻辑 ---
            bool is_bad_pose = false;
            if (has_valid_init) {
                double dt = query_time - last_valid_time;
                if (dt > 0.0001 && dt < 0.25) { 
                    double dist = (T_world_body.translation() - last_valid_pose.translation()).norm();
                    double angle_deg = Eigen::AngleAxisd(last_valid_pose.linear().inverse() * T_world_body.linear()).angle() * 57.2958;
                    
                    double v = dist / dt; 
                    double w = angle_deg / dt;

                    // 阈值：v > 1.0 m/s, w > 60 deg/s
                    if (v > 1.0 || w > 60.0) { 
                        is_bad_pose = true; 
                        std::cout << "\n\033[1;31m[X] CUT! v=" << std::fixed << std::setprecision(2) << v 
                                  << " w=" << w << " dt=" << dt << " dist=" << dist << "\033[0m" << std::endl;
                    }
                }
            }

            // --- 处理熔断 ---
            if (is_bad_pose) {
                if (!submap_cloud_->IsEmpty()) {
                    // [UPDATED] 传入当前 anchor
                    saveSubmap(submap_cloud_, submapTimes, frameCount, currLImg.reader().getHeader(), T_w_anchor);
                    submap_cloud_->Clear();
                    submapCount = 0;
                    submapTimes.clear();
                }
                has_anchor = false; // [UPDATED] 熔断后重置 Anchor
                last_valid_pose = T_world_body;
                last_valid_time = query_time;
                continue; 
            }
            
            last_valid_pose = T_world_body;
            last_valid_time = query_time;
            last_keyframe_pose = T_world_body;

            if (frameCount % 10 == 0) std::cout << "." << std::flush;

            // ----------------- 核心修复区：相对位姿累积 -----------------
            
            // 1. 如果是新的一组 Submap，设定当前帧 Pose 为 Anchor
            if (!has_anchor) {
                T_w_anchor = T_world_body;
                has_anchor = true;
            }

            auto frameCloud = generateCloudCam(currLDisp, currLImg);
            
            if (frameCloud && !frameCloud->IsEmpty()) {
                Eigen::Isometry3d T_body_cam = eCALSe3toEigen(currLImg.reader().getExtrinsic().getBodyFrame());
                
                // 2. 计算相对位姿：当前 Body 在 Anchor 坐标系下的位置
                // T_anchor_curr = T_w_anchor^-1 * T_world_body
                Eigen::Isometry3d T_anchor_curr = T_w_anchor.inverse() * T_world_body;

                // 3. 组合变换： Cam -> Body -> Anchor
                // (注意：保留你原本的 .inverse()，假设 Cam->Body 是 inverse)
                Eigen::Isometry3d T_cam_to_body = T_body_cam.inverse(); 
                Eigen::Isometry3d T_final = T_anchor_curr * T_cam_to_body;

                // 4. 变换点云到 Anchor 坐标系并累积
                frameCloud->Transform(T_final.matrix()); 
                *submap_cloud_ += *frameCloud;
                
                submapCount++;
                submapTimes.push_back(query_time);
            }
            frameCount++;

            // ----------------- Submap 满额保存 -----------------
            if (submapCount >= genParams.accumulateInterval) {
                if (!submap_cloud_->IsEmpty()) {
                    // [UPDATED] 传入当前 anchor，让 saveSubmap 把它放回世界
                    saveSubmap(submap_cloud_, submapTimes, frameCount, currLImg.reader().getHeader(), T_w_anchor);
                }
                submap_cloud_->Clear();
                submapCount = 0;
                submapTimes.clear();
                has_anchor = false; // [UPDATED] 保存完重置，准备下一组
            }
        }
    }

private:
    // 成员变量
    std::vector<double> stat_time_errors;
    std::vector<double> stat_trans_deltas;
    std::vector<double> stat_rot_deltas;
    
    vkc::PointCloudParams pcParams;
    std::string pointCloudDirPath;
    bool store_clouds;
    PointCloudGeneratorParams genParams;
    std::shared_ptr<PointCloudAccumulator> accumulator;
    double manualOffset;
    std::shared_ptr<ImageQueue> leftImgQ;
    std::shared_ptr<DisparityQueue> leftDispQ;
    std::map<double, Eigen::Isometry3d> optimized_poses_;
    std::shared_ptr<open3d::geometry::PointCloud> submap_cloud_;
    Eigen::Isometry3d last_keyframe_pose = Eigen::Isometry3d::Identity();

    // 成员函数实现
   void saveSubmap(std::shared_ptr<open3d::geometry::PointCloud>& cloud, 
                    const std::vector<double>& times, int frameCount, 
                    vkc::Header::Reader header,
                    const Eigen::Isometry3d& anchor_pose) // <--- 新增参数：锚点位姿
    {
        if (cloud->IsEmpty()) return;

        // 1. 先在局部(Anchor)坐标系下做滤波，保留细节
        if (genParams.preVoxelDownsample) cloud = cloud->VoxelDownSample(genParams.preVoxelSize);
        if (genParams.remove_statistical_outlier) {
            auto res = cloud->RemoveStatisticalOutliers(genParams.sorNeighbors, genParams.sorStddev);
            cloud = std::get<0>(res);
        }
        if (genParams.radiusOutlierRemoval) {
            auto res = cloud->RemoveRadiusOutliers(genParams.rorPoints, genParams.rorRadius);
            cloud = std::get<0>(res);
        }

        // 2. 把整坨已经对齐好的点云，从 Anchor 变回 World
        cloud->Transform(anchor_pose.matrix()); 

        // 3. 保存 (用第一帧或中间帧的时间戳命名都可以，这里沿用中间帧逻辑仅用于命名)
        double mid_t = times.empty() ? 0 : times[times.size()/2]; 
        std::string path = pointCloudDirPath + "/" + std::to_string((uint64_t)(mid_t*1e9)) + "_submap_" + std::to_string(frameCount) + ".pcd";
        
        if (store_clouds) open3d::io::WritePointCloud(path, *cloud);
        if (accumulator) accumulator->process(cloud, header);
        
        // std::cout << "[Submap] Saved with Anchor logic. Pts:" << cloud->points_.size() << std::endl;
    }
    void printDiagnostics(int frameCount) {
        if (stat_trans_deltas.empty()) return;
        double mean_t = std::accumulate(stat_time_errors.begin(), stat_time_errors.end(), 0.0) / (stat_time_errors.empty() ? 1 : stat_time_errors.size());
        
        std::vector<double> st = stat_trans_deltas; std::sort(st.begin(), st.end());
        std::vector<double> sr = stat_rot_deltas; std::sort(sr.begin(), sr.end());
        double p99_trans = st[(int)(st.size() * 0.99)];
        double p99_rot = sr[(int)(sr.size() * 0.99)];

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "\n=== [DIAG " << frameCount << "] Lag Mean: " << mean_t << "ms | Jitter P99: " 
                  << p99_trans << "mm / " << p99_rot << "deg ===" << std::endl;
        
        stat_time_errors.clear(); stat_trans_deltas.clear(); stat_rot_deltas.clear();
    }

    template <typename T>
    std::optional<vkc::Shared<T>> findAndConsumeNearest(std::deque<vkc::Shared<T>>& buf, uint64_t target_ns, int64_t tol_ns) {
        std::optional<vkc::Shared<T>> best = std::nullopt;
        int64_t min_diff = tol_ns + 1;
        auto it = buf.begin(); auto it_best = buf.end();
        while (it != buf.end()) {
            uint64_t item_ts = it->reader().getHeader().getStampMonotonic();
            int64_t diff = (int64_t)item_ts - (int64_t)target_ns;
            if (diff < -tol_ns) { it++; continue; }
            if (diff > tol_ns) break;
            int64_t abs_diff = std::abs(diff);
            if (abs_diff < min_diff) { min_diff = abs_diff; best = *it; it_best = it; }
            it++;
        }
        if (best && it_best != buf.end()) buf.erase(buf.begin(), std::next(it_best)); 
        else {
            while(!buf.empty()) {
                uint64_t ts = buf.front().reader().getHeader().getStampMonotonic();
                if ((int64_t)target_ns - (int64_t)ts > 100000000) buf.pop_front();
                else break;
            }
        }
        return best;
    }

    bool getOptimizedPose(double t, Eigen::Isometry3d& out) {
        if (optimized_poses_.empty()) return false;
        auto it = optimized_poses_.lower_bound(t);
        if (it == optimized_poses_.begin() || it == optimized_poses_.end()) return false;
        auto prev = std::prev(it);
        double dist_to_nearest = std::min(std::abs(t - prev->first), std::abs(t - it->first));
        stat_time_errors.push_back(dist_to_nearest * 1000.0);
        
        if (std::abs(it->first - prev->first) > 2.0) return false; 
        double alpha = (t - prev->first)/(it->first - prev->first);
        out.translation() = prev->second.translation() * (1-alpha) + it->second.translation() * alpha;
        out.linear() = Eigen::Quaterniond(prev->second.linear()).slerp(alpha, Eigen::Quaterniond(it->second.linear())).toRotationMatrix();
        return true;
    }

    std::shared_ptr<open3d::geometry::PointCloud> generateCloudCam(vkc::Shared<vkc::Disparity> disp, vkc::Shared<vkc::Image> img) {
        auto iR = img.reader(); cv::Mat bgr_mat; 
        try {
            cv::Mat temp;
            if (iR.getEncoding() == vkc::Image::Encoding::JPEG) {
                cv::Mat raw(1, iR.getData().size(), CV_8UC1, (void*)iR.getData().begin());
                temp = cv::imdecode(raw, cv::IMREAD_COLOR);
            } else if (iR.getEncoding() == vkc::Image::Encoding::MONO8) {
                cv::Mat mono(iR.getHeight(), iR.getWidth(), CV_8UC1, const_cast<unsigned char *>(iR.getData().asBytes().begin()));
                cv::cvtColor(mono, temp, cv::COLOR_GRAY2BGR);
            } else {
                size_t expected = iR.getWidth() * iR.getHeight() * 3;
                if (iR.getData().size() >= expected) temp = cv::Mat(iR.getHeight(), iR.getWidth(), CV_8UC3, const_cast<unsigned char *>(iR.getData().asBytes().begin()));
            }
            if (!temp.empty()) bgr_mat = temp;
        } catch (...) { return std::make_shared<open3d::geometry::PointCloud>(); }

        auto vkCloud = vkc::convertToPointCloud(disp, bgr_mat.data, pcParams);
        auto out = std::make_shared<open3d::geometry::PointCloud>();
        auto ptsData = vkCloud.reader().getPoints().asBytes();
        int stride = (int)vkCloud.reader().getPointStride();
        if (stride <= 0 || ptsData.size() == 0) return out;

        for(size_t i = 0; i < ptsData.size() / stride; ++i) {
            const uint8_t* p = ptsData.begin() + i * stride;
            float x, y, z; std::memcpy(&x, p + 0, 4); std::memcpy(&y, p + 4, 4); std::memcpy(&z, p + 8, 4);
            if (!std::isfinite(x) || x*x+y*y+z*z < 0.1 || x*x+y*y+z*z > pcParams.maxDepth * pcParams.maxDepth) continue;
            out->points_.push_back({(double)x, (double)y, (double)z});
            out->colors_.push_back({p[12]/255.0, p[13]/255.0, p[14]/255.0});
        }
        return out;
    }
};

// ===================== Part 4: Receivers =====================
template <typename T, typename Q>
class SimpleReceiver : public vkc::Receiver<T> {
public:
    SimpleReceiver(std::shared_ptr<Q> q, std::string topic_name) : queue(q), name(topic_name) {}
    vkc::ReceiverStatus handle(const vkc::Message<vkc::Shared<T>> &msg) override {
        if(queue) queue->push(msg.payload);
        return vkc::ReceiverStatus::Open;
    }
private:
    std::shared_ptr<Q> queue;
    std::string name;
};

// ===================== Part 5: Main =====================
int main(int argc, char *argv[]) {
    ProgramArgs args;
    PointCloudGeneratorParams genParams;
    CLI::App app;
    app.add_option("input", args.inputFile, "MCAP file")->capture_default_str();
    app.add_option("-o,--output", args.outputDir, "Output dir")->required();
    app.add_option("-c,--config", args.config_file, "Config")->required();
    app.add_option("--pose-file", args.poseFile, "Poses")->required();
    app.add_option("--manual-offset", args.manualOffset, "Offset");
    app.add_flag("--store-clouds", args.store_clouds);
    app.add_flag("--publish_clouds", args.publish_clouds);
    app.add_option("--output_topic", args.output_topic);
    app.add_option("-v,--device-version", args.deviceVersion);
    
    app.add_flag("--store-disparity", args.store_disparity);
    app.add_flag("--store-images", args.store_images);
    app.add_flag("--store-cumulative", args.store_cumulative);
    app.add_option("--input_cloud_topic", args.input_cloud_topic);
    app.add_option("--z-color-period", args.z_color_period);
    app.add_option("--disparity_suffix", args.disparity_suffix);
    app.add_option("-r,--playback-rate", args.playbackRate);

    CLI11_PARSE(app, argc, argv);

    if (args.config_file != "") {
        std::ifstream ifs(args.config_file);
        if(ifs.is_open()) {
            cereal::JSONInputArchive archive(ifs);
            archive(cereal::make_nvp("point_cloud_generator", genParams));
        }
    }

    std::shared_ptr<vkc::DataSource> source;
    auto visualkit = vkc::VisualKit::create(std::nullopt);
    if (args.inputFile != "") {
        mcap::ReadMessageOptions opts;
        source = std::shared_ptr<vkc::DataSource>(vkc::McapSource::create(args.inputFile, opts, args.playbackRate));
    }
    vkc::DataSource* activeSource = source ? source.get() : &visualkit->source();

    std::shared_ptr<PointCloudAccumulator> acc = nullptr;
    if (args.publish_clouds) {
        auto rx = visualkit->sink().obtain(args.output_topic, vkc::Type<vkc::PointCloud>());
        acc = std::make_shared<PointCloudAccumulator>(args.outputDir, true, args.output_topic, std::move(rx));
    }

    vkc::PointCloudParams pcParams; 
    pcParams.maxDepth = genParams.maxDepth; pcParams.disparityOffset = genParams.disparityOffset;
    
    auto generator = std::make_shared<PointCloudGenerator>(
        pcParams, args.outputDir, args.store_clouds, genParams, acc, args.manualOffset
    );
    if (!args.poseFile.empty()) generator->loadOptimizedPoses(args.poseFile);

    std::cout << "Installing receivers..." << std::endl;
    
    std::string topic_img = "S1/stereo1_l";
    std::string topic_disp = "S1/stereo1_l/disparity";
    std::cout << "[Config] Listening to Image: " << topic_img << std::endl;
    std::cout << "[Config] Listening to Disparity: " << topic_disp << std::endl;

    activeSource->install(topic_img, std::make_unique<SimpleReceiver<vkc::Image, ImageQueue>>(generator->getLeftImgQ(), "Image"));
    activeSource->install(topic_disp, std::make_unique<SimpleReceiver<vkc::Disparity, DisparityQueue>>(generator->getLeftDispQ(), "Disparity"));

    std::thread t([generator](){ generator->processStereoStream(); });
    t.detach();

    std::cout << "Running..." << std::endl;
    visualkit->sink().start();
    if (source) source->start();
    vkc::waitForCtrlCSignal();
    return 0;
}