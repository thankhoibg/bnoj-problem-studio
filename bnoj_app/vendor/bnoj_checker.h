// BNOJ Problem Studio: đăng ký checker dùng chung cho Themis (C7External) và kiểu testlib.
//
//   #include "bnoj_checker.h"
//   int main(int argc, char* argv[]) {
//       registerChecker(argc, argv, "MABAI");
//       ... dùng inf (input), ouf (output thí sinh), ans (đáp án) như testlib ...
//   }
//
// - Biên dịch với -DTHEMIS: theo giao thức C7External của Themis. stdin có 2 dòng: thư mục dữ liệu test
//   (chứa MABAI.inp, MABAI.out) và thư mục hoạt động (chứa MABAI.out của thí sinh). Checker in nhận xét
//   ra stdout, dòng cuối là điểm 0..1. File thực thi phải tên CheckMABAI.exe, đặt trong thư mục bài.
// - Biên dịch thường: checker testlib nhận argv <input> <output> <answer> (Polygon, VNOJ, BNOJ...).
#ifndef BNOJ_CHECKER_H_
#define BNOJ_CHECKER_H_

#include "testlib_themis_cms.h"

#ifdef THEMIS
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

inline std::string bnoj_trim_line_(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

inline std::string bnoj_join_(std::string dir, const std::string& name) {
    if (!dir.empty() && dir.back() != '\\' && dir.back() != '/') dir += '\\';
    return dir + name;
}

#ifdef _WIN32
// Tên thư mục Themis gửi là UTF-8; fopen của MinGW dùng bảng mã ANSI nên đường dẫn có tiếng Việt
// sẽ mở sai. Khi đó chép file sang thư mục tạm (đường dẫn ASCII) bằng API Unicode rồi đọc bản chép.
inline std::vector<std::wstring>& bnoj_temp_files_() {
    static std::vector<std::wstring> files;
    return files;
}

inline void bnoj_cleanup_temp_() {
    for (const std::wstring& file : bnoj_temp_files_()) DeleteFileW(file.c_str());
}

inline std::string bnoj_open_path_(const std::string& utf8) {
    bool ascii = true;
    for (unsigned char c : utf8) ascii = ascii && c < 128;
    if (ascii) return utf8;
    int length = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, NULL, 0);
    if (length <= 0) return utf8;
    std::wstring wide(length, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, &wide[0], length);
    wchar_t temp_dir[MAX_PATH + 1], temp_file[MAX_PATH + 1];
    if (!GetTempPathW(MAX_PATH + 1, temp_dir) || !GetTempFileNameW(temp_dir, L"bnj", 0, temp_file)) return utf8;
    if (!CopyFileW(wide.c_str(), temp_file, FALSE)) {
        DeleteFileW(temp_file);
        return utf8;  // file không tồn tại: để testlib báo lỗi như bình thường
    }
    if (bnoj_temp_files_().empty()) std::atexit(bnoj_cleanup_temp_);
    bnoj_temp_files_().push_back(temp_file);
    int size = WideCharToMultiByte(CP_ACP, 0, temp_file, -1, NULL, 0, NULL, NULL);
    std::string narrow(size, '\0');
    WideCharToMultiByte(CP_ACP, 0, temp_file, -1, &narrow[0], size, NULL, NULL);
    narrow.resize(narrow.find('\0') == std::string::npos ? narrow.size() : narrow.find('\0'));
    return narrow;
}
#else
inline std::string bnoj_open_path_(const std::string& path) { return path; }
#endif

inline void registerChecker(int, char*[], const std::string& code) {
    std::string data_dir, work_dir;
    std::getline(std::cin, data_dir);
    std::getline(std::cin, work_dir);
    data_dir = bnoj_trim_line_(data_dir);
    work_dir = bnoj_trim_line_(work_dir);
    std::string input = bnoj_open_path_(bnoj_join_(data_dir, code + ".inp"));
    std::string answer = bnoj_open_path_(bnoj_join_(data_dir, code + ".out"));
    std::string output = bnoj_open_path_(bnoj_join_(work_dir, code + ".out"));
    registerTestlib(3, input.c_str(), output.c_str(), answer.c_str());
}
#else
inline void registerChecker(int argc, char* argv[], const std::string&) {
    registerTestlibCmd(argc, argv);
}
#endif

#endif  // BNOJ_CHECKER_H_
