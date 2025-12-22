#include <iostream>
#include <fstream>
#include <iomanip>
#include <map>
#include <vector>
#include <cmath>
#include <cstring> 
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <numeric>
#include <algorithm>

#define MCAP_IMPLEMENTATION
#include <mcap/reader.hpp>

#include "trajectory/CalibLoader.hpp"
#include <vk_sdk/capnp/odometry3d.capnp.h>
#include <vk_sdk/capnp/image.capnp.h>
#include <capnp/serialize.h>

using namespace trajectory;

// ===================== 新增结构体与辅助函数 =====================

struct TimedPose {
    double t;                 // seconds (image time)
    Eigen::Isometry3d T;      // world -> body
};

// 核心：四元数平均 (用于旋转平滑)
Eigen::Quaterniond averageQuaternions(const std::vector<Eigen::Quaterniond>& qs) {
    if (qs.empty()) return Eigen::Quaterniond::Identity();
    Eigen::Vector4d acc(0, 0, 0, 0);
    Eigen::Quaterniond q_ref = qs.front();
    for (auto q : qs) {
        if (q.dot(q_ref) < 0) q.coeffs() *= -1.0; // 符号对齐
        acc += q.coeffs();
    }
    acc.normalize();
    return Eigen::Quaterniond(acc);
}

// 辅助函数：对齐内存
std::vector<uint64_t> align_data(const std::byte* data, size_t size) {
    size_t word_count = (size + 7) / 8;
    std::vector<uint64_t> aligned_buffer(word_count);
    std::memcpy(aligned_buffer.data(), data, size);
    return aligned_buffer;
}

// 统计结构体
struct PoseStats {
    std::vector<double> time_diffs; 
    std::vector<double> trans_deltas; 
    std::vector<double> rot_deltas;   
};

// =============================================================

void process_offline_mcap(const std::string& mcap_in, const std::string& json_in, const std::string& txt_out) {
    // 1. 加载标定
    CalibLoader calib;
    if (!calib.load(json_in)) {
        throw std::runtime_error("Could not load calibration JSON");
    }
    int64_t offset_ns = calib.getCamTimeOffsetNs();
    std::cout << "[Step 1] Calibration loaded. Offset: " << offset_ns << " ns" << std::endl;

    // 2. 打开 MCAP
    mcap::McapReader reader;
    auto status = reader.open(mcap_in);
    if (!status.ok()) throw std::runtime_error("Failed to open MCAP");

    const std::string VIO_TOPIC = "S1/vio_odom"; 
    const std::string LEFT_CAM_TOPIC = "S1/stereo1_l";

    // 3. 读取 VIO 并存入 Map
    std::cout << "[Step 2] Reading VIO poses..." << std::endl;
    std::map<int64_t, Eigen::Isometry3d> vio_map;
    mcap::ReadMessageOptions vio_options;
    vio_options.topicFilter = [&](std::string_view topic) { return topic == VIO_TOPIC; };
    
    for (const auto& msg : reader.readMessages([](const auto&){}, vio_options)) {
        auto aligned_buf = align_data(msg.message.data, msg.message.dataSize);
        capnp::FlatArrayMessageReader cap_reader(kj::ArrayPtr<const capnp::word>(reinterpret_cast<const capnp::word*>(aligned_buf.data()), aligned_buf.size()));
        auto odom = cap_reader.getRoot<vkc::Odometry3d>();
        auto pos = odom.getPose().getPosition();
        auto rot = odom.getPose().getOrientation();
        
        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.translation() << pos.getX(), pos.getY(), pos.getZ();
        T.linear() = Eigen::Quaterniond(rot.getW(), rot.getX(), rot.getY(), rot.getZ()).toRotationMatrix();
        vio_map[odom.getHeader().getStampMonotonic()] = T;
    }
    if (vio_map.empty()) throw std::runtime_error("No VIO data found!");

    // 4. 连续化重采样 (不再丟帧)
    std::cout << "[Step 3] Resampling Trajectory to Image Frames..." << std::endl;
    std::vector<TimedPose> raw_buffer;
    TimedPose last_good;
    bool has_last_good = false;
    int dropped_logic_count = 0;

    mcap::ReadMessageOptions img_options;
    img_options.topicFilter = [&](std::string_view topic) { return topic == LEFT_CAM_TOPIC; };

    for (const auto& msg : reader.readMessages([](const auto&){}, img_options)) {
        auto aligned_buf = align_data(msg.message.data, msg.message.dataSize);
        capnp::FlatArrayMessageReader cap_reader(kj::ArrayPtr<const capnp::word>(reinterpret_cast<const capnp::word*>(aligned_buf.data()), aligned_buf.size()));
        auto img = cap_reader.getRoot<vkc::Image>();
        
        int64_t img_t = img.getHeader().getStampMonotonic();
        int64_t query_t = img_t + offset_ns;
        double t_img_sec = (double)img_t * 1e-9;

        auto it = vio_map.lower_bound(query_t);
        Eigen::Isometry3d T_interp;
        bool current_valid = true;

        if (it == vio_map.begin()) {
            T_interp = it->second;
        } else if (it == vio_map.end()) {
            T_interp = std::prev(it)->second;
        } else {
            auto it0 = std::prev(it);
            auto it1 = it;
            double dt_vio = (double)(it1->first - it0->first) * 1e-9;
            if (dt_vio > 0.15) current_valid = false; // VIO 断裂

            double alpha = (double)(query_t - it0->first) / (double)(it1->first - it0->first);
            T_interp.translation() = it0->second.translation() * (1.0 - alpha) + it1->second.translation() * alpha;
            Eigen::Quaterniond q0(it0->second.linear());
            Eigen::Quaterniond q1(it1->second.linear());
            T_interp.linear() = q0.slerp(alpha, q1).toRotationMatrix();
        }

        // 速度/断裂熔断逻辑
        if (has_last_good) {
            double dp = (T_interp.translation() - last_good.T.translation()).norm();
            double dt = t_img_sec - last_good.t;
            if (!current_valid || (dt > 0 && dp/dt > 2.0)) {
                T_interp = last_good.T; // Hold 上一帧，防止突变
                dropped_logic_count++;
            }
        }

        raw_buffer.push_back({t_img_sec, T_interp});
        last_good = raw_buffer.back();
        has_last_good = true;
    }

    // 5. 滑窗平滑 (消除高频噪声)
    std::cout << "[Step 4] Applying Smoothing Window (0.2s)..." << std::endl;
    std::vector<TimedPose> smooth_buffer;
    const double WIN = 0.2; 
    PoseStats stats;

    for (size_t i = 0; i < raw_buffer.size(); ++i) {
        std::vector<Eigen::Vector3d> ps;
        std::vector<Eigen::Quaterniond> qs;

        for (size_t j = 0; j < raw_buffer.size(); ++j) {
            if (std::abs(raw_buffer[j].t - raw_buffer[i].t) <= WIN) {
                ps.push_back(raw_buffer[j].T.translation());
                qs.emplace_back(raw_buffer[j].T.linear());
            }
        }

        // [修复] 显式构造初始值对象，避免 std::accumulate 报错
        Eigen::Vector3d initial_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d p_avg = std::accumulate(ps.begin(), ps.end(), initial_sum) / ps.size();
        Eigen::Quaterniond q_avg = averageQuaternions(qs);

        Eigen::Isometry3d T_smooth = Eigen::Isometry3d::Identity();
        T_smooth.linear() = q_avg.toRotationMatrix();
        T_smooth.translation() = p_avg;
        smooth_buffer.push_back({raw_buffer[i].t, T_smooth});

        // 记录统计数据 (与上一帧比较)
        if (i > 0) {
            double d_trans = (T_smooth.translation() - smooth_buffer[i-1].T.translation()).norm();
            double d_rot = Eigen::Quaterniond(T_smooth.linear()).angularDistance(Eigen::Quaterniond(smooth_buffer[i-1].T.linear())) * 57.2958;
            stats.trans_deltas.push_back(d_trans * 1000.0);
            stats.rot_deltas.push_back(d_rot);
        }
    }

    // 6. 最终导出
    std::cout << "[Step 5] Exporting to " << txt_out << "..." << std::endl;
    std::ofstream out_file(txt_out);
    out_file << std::fixed << std::setprecision(9);
    for (const auto& p : smooth_buffer) {
        Eigen::Quaterniond q(p.T.linear());
        out_file << p.t << " " 
                 << p.T.translation().x() << " " << p.T.translation().y() << " " << p.T.translation().z() << " "
                 << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
    }

    // 打印质量报告
    std::cout << "\n=== TRAJECTORY QUALITY REPORT (SMOOTHED) ===" << std::endl;
    if (!stats.trans_deltas.empty()) {
        std::sort(stats.trans_deltas.begin(), stats.trans_deltas.end());
        std::cout << "[Motion] Trans Jitter 99%: " << stats.trans_deltas[stats.trans_deltas.size() * 0.99] << " mm" << std::endl;
    }
    if (!stats.rot_deltas.empty()) {
        std::sort(stats.rot_deltas.begin(), stats.rot_deltas.end());
        std::cout << "[Motion] Rot Jitter 99%: " << stats.rot_deltas[stats.rot_deltas.size() * 0.99] << " deg" << std::endl;
    }
    std::cout << "[Result] Exported: " << smooth_buffer.size() << " frames." << std::endl;
    std::cout << "[Result] Smoothed/Held frames: " << dropped_logic_count << std::endl;
    std::cout << "--------------------------------------------" << std::endl;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: ./trajectory_optimizer <input.mcap> <saved_calib.json> <output_poses.txt>" << std::endl;
        return -1;
    }
    try {
        process_offline_mcap(argv[1], argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::cerr << "Fatal Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}