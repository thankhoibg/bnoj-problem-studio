# Thư viện checker bên thứ ba

- `testlib_themis_cms.h`: testlib 0.9.44 của Mike Mirzayanov (MIT), bản tùy biến hỗ trợ Themis/CMS của
  skyvn97 (https://github.com/skyvn97/testlib/blob/customized-testlib/testlib_themis_cms.h, nhánh
  `customized-testlib`). Giữ nguyên, không sửa.
- `bnoj_checker.h`: của BNOJ Problem Studio. `registerChecker(argc, argv, "MÃ")` theo giao thức Themis
  C7External khi biên dịch với `-DTHEMIS`, ngược lại là checker testlib thường.
