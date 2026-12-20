from __future__ import annotations

from dotenv import load_dotenv
import streamlit as st

import json
import os

from bnoj_app.artifacts import GeneratorError, build_source_zip, retarget_tests_zip, run_generator
from bnoj_app.deepseek import (
    call_json,
    FIELD_LABELS, GenerationError, ensure_vision_model, load_api_config, refine_package,
    split_files, split_problem_set,
)
from bnoj_app.images import (
    DOCUMENT_EXTENSIONS, MAX_BATCH_PAGES, MAX_DOCUMENT_PAGES, MAX_IMAGES, load_document, load_files,
    validate_images,
)
from bnoj_app.jobs import submit_generation, submit_verification
from bnoj_app.models import GenerationOptions, ProblemPackage, parse_pages, validate_problem_code
from bnoj_app.prompts import build_split_idea
from bnoj_app.storage import (
    add_revision, get_job, get_job_images, get_options, get_revision, get_revisions, init_db,
    get_themis_checker, latest_verification, list_jobs, save_themis_checker, set_job_options, set_problem_code,
    verification_for_revision,
)
from bnoj_app.runner import find_cpp_compiler
from bnoj_app.themis import (
    DEFAULT_EVALUATOR, DEFAULT_POINTS, JURY_DIR, ThemisProblem, build_contest, tests_from_zip,
    write_contest, zip_contest,
)
from bnoj_app.themis_checker import CheckerBuildError, ThemisChecker, build_themis_checker, fingerprint

PAGE_CREATE = "Tạo truy vấn"
MODE_SINGLE = "Một bài"
MODE_MULTI = "Nhiều bài cùng lúc (nhiều file / bộ đề)"
GROUP_PER_FILE = "Mỗi file là một đề riêng (file có thể chứa 1 hoặc nhiều bài)"
GROUP_ONE_SET = "Tất cả file là các trang của cùng một bộ đề (theo thứ tự tải lên)"
PAGE_HISTORY = "Lịch sử kết quả"
PAGE_THEMIS = "Tạo contest Themis"


load_dotenv()
st.set_page_config(page_title="BNOJ Problem Studio", page_icon="🧩", layout="wide")


@st.cache_resource
def initialize_database() -> bool:
    init_db()
    return True


initialize_database()
st.session_state.setdefault("tests_zip", {})
api_key, default_base_url, default_model = load_api_config(st.secrets)

st.title("🧩 BNOJ Problem Studio")
st.caption("Tạo nhiều bài song song, lưu lịch sử và tinh chỉnh từng phần với ít token.")

with st.sidebar:
    page = st.radio("Điều hướng", [PAGE_CREATE, PAGE_HISTORY, PAGE_THEMIS])
    st.header("Cấu hình DeepSeek")
    base_url = st.text_input("Base URL", value=default_base_url)
    model = st.text_input(
        "Model", value=default_model,
        help="deepseek-flash: model DeepSeek duy nhất đọc được ảnh và rẻ nhất.",
    )
    manual_key = st.text_input("API key", type="password", help="Không được lưu vào lịch sử/SQLite.")
    effective_key = manual_key or api_key
    st.caption("API key: " + ("đã cấu hình ✅" if effective_key else "chưa cấu hình ⚠️"))
    st.warning("Hãy xem lại generator trước khi chạy code do AI sinh.")


def status_text(status: str) -> str:
    return {
        "queued": "⏳ Đang chờ", "running": "🔄 Đang chạy",
        "completed": "✅ Hoàn tất", "failed": "❌ Lỗi",
    }.get(status, status)


def verify_badge(job: dict) -> str:
    """Nhãn ngắn về lần kiểm chứng gần nhất của một bài."""
    status, verdict = job.get("verify_status"), job.get("verify_verdict")
    if not status:
        return ""
    if status in ("queued", "running"):
        return "🧪 đang kiểm chứng"
    if status == "failed":
        return "🧪 lỗi kiểm chứng"
    return "🧪 " + {"passed": "đạt", "warning": "đạt + cảnh báo", "failed": "không đạt"}.get(verdict or "", "?")


HAS_COMPILER = bool(find_cpp_compiler())
AUTO_VERIFY_HELP = (
    "Sau khi sinh xong, tự chạy pipeline kiểm chứng kiểu AutoCode (validator, test 4 chiến lược, đối chiếu "
    "với lời giải trâu, mutation, time limit). Thêm khoảng 3–8 phút và vài cent mỗi bài. Cần g++."
)


def load_editor(revision_id: int, package: ProblemPackage) -> None:
    if st.session_state.get("loaded_revision") == revision_id:
        return
    st.session_state.loaded_revision = revision_id
    st.session_state.edit_title = package.title
    st.session_state.edit_statement = package.statement_markdown
    st.session_state.edit_explanation = package.solution_explanation
    st.session_state.edit_solution = package.solution_code
    st.session_state.edit_generator = package.generator_code
    # Các file của bước kiểm chứng không có ô sửa riêng: giữ nguyên theo revision đang xem.
    st.session_state.edit_verify_files = {
        "brute_code": package.brute_code,
        "validator_code": package.validator_code,
        "test_generator_code": package.test_generator_code,
        "checker_code": package.checker_code,
    }


def package_from_editor() -> ProblemPackage:
    return ProblemPackage(
        title=st.session_state.edit_title,
        statement_markdown=st.session_state.edit_statement,
        solution_explanation=st.session_state.edit_explanation,
        solution_code=st.session_state.edit_solution,
        generator_code=st.session_state.edit_generator,
        **st.session_state.get("edit_verify_files", {}),
    )


VERDICT_TEXT = {
    "passed": "✅ Đạt", "warning": "⚠️ Đạt kèm cảnh báo", "failed": "❌ Không đạt",
}
STAGE_ICON = {"ok": "✅", "warn": "⚠️", "fail": "❌"}


if page == PAGE_CREATE:
    st.subheader("Tạo truy vấn mới")
    create_mode = st.radio("Chế độ", [MODE_SINGLE, MODE_MULTI], horizontal=True, key="create_mode")

if page == PAGE_CREATE and create_mode == MODE_SINGLE:
    st.info("Sau khi đưa vào hàng đợi, bạn có thể nhập bài tiếp theo ngay. Tối đa 3 truy vấn gọi API đồng thời.")
    with st.form("generation_form", clear_on_submit=False):
        uploads = st.file_uploader(
            f"Đề bài dạng ảnh hoặc PDF (tùy chọn, tổng tối đa {MAX_IMAGES} trang/ảnh)",
            type=DOCUMENT_EXTENSIONS, accept_multiple_files=True,
            help="Ảnh chụp/scan đề, file PDF, hình minh họa, bảng... Mọi file ở đây thuộc CÙNG một bài; "
                 "muốn tải đề nhiều bài hãy chọn chế độ 'Nhiều bài cùng lúc'. Khi có đề, phần ý tưởng "
                 "bên dưới có thể để trống hoặc dùng làm chỉ dẫn bổ sung.",
        )
        idea = st.text_area(
            "Ý tưởng bài toán / chỉ dẫn bổ sung", height=180,
            placeholder="Ví dụ: Cho số nguyên dương n, kiểm tra tổng chữ số... "
                        "(có thể để trống nếu đã gửi ảnh đề)",
        )
        first, second, third = st.columns(3)
        with first:
            problem_code = st.text_input("Mã bài", placeholder="SUMPRIME")
            difficulty = st.selectbox("Độ khó", ["Dễ", "Trung bình", "Khó"])
        with second:
            test_count = st.number_input("Số test", 1, 100, 20)
            seed = st.number_input("Seed", 0, 2_147_483_647, 2026)
        with third:
            time_limit = st.number_input("Time limit (ms)", 100, 10000, 1000, step=100)
            memory_limit = st.number_input("Memory limit (MB)", 16, 1024, 256, step=16)
        extra = st.text_area("Yêu cầu bổ sung", height=70)
        auto_verify = st.checkbox(
            "🧪 Tự kiểm chứng sau khi sinh", value=HAS_COMPILER, disabled=not HAS_COMPILER, help=AUTO_VERIFY_HELP,
        )
        submitted = st.form_submit_button("➕ Thêm vào hàng đợi", type="primary", use_container_width=True)
    if submitted:
        try:
            code = validate_problem_code(problem_code)
            images = validate_images(load_document([(f.name, f.getvalue()) for f in uploads])) if uploads else []
            if not images and len(idea.strip()) < 15:
                raise ValueError("Mô tả ý tưởng cần ít nhất 15 ký tự (hoặc gửi kèm ảnh đề bài).")
            ensure_vision_model(model, images)
            if not effective_key:
                raise ValueError("Chưa cấu hình API key.")
            options = GenerationOptions(
                difficulty=difficulty, test_count=int(test_count), seed=int(seed),
                time_limit_ms=int(time_limit), memory_limit_mb=int(memory_limit),
                extra_requirements=extra, auto_verify=bool(auto_verify and HAS_COMPILER),
            )
            job_id = submit_generation(
                idea, code, options, effective_key, base_url, model, images
            )
            suffix = f" kèm {len(images)} trang/ảnh" if images else ""
            st.success(f"Đã thêm truy vấn {code}{suffix} vào hàng đợi (ID: {job_id}). Bạn có thể tạo truy vấn tiếp theo.")
        except (ValueError, GenerationError) as exc:
            st.error(str(exc))

    st.subheader("Trạng thái gần đây")
    if st.button("🔄 Làm mới trạng thái"):
        st.rerun()
    recent = list_jobs(8)
    if not recent:
        st.caption("Chưa có truy vấn nào.")
    for job in recent:
        image_note = f" · 🖼️ {job['image_count']} ảnh" if job["image_count"] else ""
        badge = f" · {verify_badge(job)}" if verify_badge(job) else ""
        st.write(f"**{job['problem_code']}** · {status_text(job['status'])}{badge} · {job['revision_count']} phiên bản{image_note} · `{job['id']}`")

elif page == PAGE_CREATE:
    import pandas as pd

    st.info(
        "Tải nhiều file PDF/ảnh cùng lúc. AI đọc đề để liệt kê các bài, mã bài và trang của từng bài "
        "(thường mỗi file một bài, nhưng một file chứa nhiều bài cũng được tự tách). "
        "Kiểm tra/sửa bảng rồi đưa các bài vào hàng đợi; mỗi bài chỉ gửi kèm đúng các trang của nó."
    )
    files = st.file_uploader(
        f"File đề — PDF hoặc ảnh, chọn nhiều file (mỗi file tối đa {MAX_DOCUMENT_PAGES} trang, "
        f"tổng tối đa {MAX_BATCH_PAGES} trang)",
        type=DOCUMENT_EXTENSIONS, accept_multiple_files=True, key="split_files",
    )
    grouping = st.radio(
        "Cách nhóm file", [GROUP_PER_FILE, GROUP_ONE_SET], key="split_grouping",
        help="Chọn cách 2 khi một bộ đề được chụp thành nhiều ảnh (mỗi ảnh một trang) "
             "hoặc một bài trải trên nhiều file.",
    )
    hint = st.text_input(
        "Ghi chú cho AI khi tách (tùy chọn)",
        placeholder="Ví dụ: đề có 4 bài, trang 1 là trang bìa",
    )
    if st.button("🔍 Phân tích bộ đề", type="primary", disabled=not files):
        try:
            if not effective_key:
                raise ValueError("Chưa cấu hình API key.")
            uploaded = [(f.name, f.getvalue()) for f in files or []]
            split_warnings: list[str] = []
            if grouping == GROUP_PER_FILE:
                with st.spinner("Đang chuyển PDF thành ảnh..."):
                    groups = load_files(uploaded)
                with st.spinner(f"AI đang đọc {len(groups)} file để tách bài..."):
                    found, doc_pages, split_usage, split_warnings = split_files(
                        groups, effective_key, base_url, model, hint
                    )
            else:
                with st.spinner("Đang chuyển PDF thành ảnh..."):
                    doc_pages = load_document(uploaded)
                with st.spinner(f"AI đang đọc {len(doc_pages)} trang để tách bài..."):
                    found, split_usage = split_problem_set(doc_pages, effective_key, base_url, model, hint)
            st.session_state.split = {
                "pages": doc_pages, "problems": found, "usage": split_usage, "warnings": split_warnings,
            }
            st.session_state.pop("split_editor", None)
        except (ValueError, GenerationError) as exc:
            st.error(str(exc))

    if done := st.session_state.pop("split_submitted", None):
        st.success("Đã đưa vào hàng đợi: " + ", ".join(done) + ". Xem tiến độ ở trang Lịch sử kết quả.")

    split = st.session_state.get("split")
    if split:
        doc_pages = split["pages"]
        usage = split["usage"]
        st.caption(
            f"Tìm thấy {len(split['problems'])} bài trong {len(doc_pages)} trang · "
            f"token input: {usage.get('prompt_tokens')}, output: {usage.get('completion_tokens')}"
        )
        for warning in split.get("warnings", []):
            st.warning(warning)
        with st.expander(f"Xem {len(doc_pages)} trang đã gửi"):
            thumb_cols = st.columns(4)
            for index, img in enumerate(doc_pages):
                thumb_cols[index % 4].image(
                    img.data, caption=f"Trang {index + 1} · {img.name}", use_container_width=True
                )

        table = pd.DataFrame([
            {
                "Chọn": True,
                "Mã bài": p.problem_code,
                "Nguồn mã": "📄 Trong đề" if p.code_from_document else "🤖 AI đặt",
                "Tiêu đề": p.title,
                "File": p.source or "",
                "Trang": ", ".join(map(str, p.pages)),
                "TL (ms)": p.time_limit_ms,
                "ML (MB)": p.memory_limit_mb,
                "Tóm tắt": p.summary,
            }
            for p in split["problems"]
        ])
        st.markdown("**Danh sách bài** — sửa trực tiếp trong bảng; *Trang* nhận dạng `1, 2` hoặc `3-5` "
                    "(đánh số liên tục qua mọi file, xem số trang trong phần ảnh ở trên). "
                    "TL/ML để trống sẽ dùng giá trị mặc định bên dưới.")
        edited = st.data_editor(
            table, key="split_editor", num_rows="dynamic", use_container_width=True, hide_index=True,
            column_config={
                "Chọn": st.column_config.CheckboxColumn(default=True, width="small"),
                "Mã bài": st.column_config.TextColumn(required=True, max_chars=40),
                "Nguồn mã": st.column_config.TextColumn(disabled=True, width="small"),
                "File": st.column_config.TextColumn(disabled=True, width="small"),
                "Trang": st.column_config.TextColumn(required=True, width="small"),
                "TL (ms)": st.column_config.NumberColumn(min_value=100, max_value=10000, step=100, width="small"),
                "ML (MB)": st.column_config.NumberColumn(min_value=16, max_value=1024, step=16, width="small"),
                "Tóm tắt": st.column_config.TextColumn(width="large"),
            },
        )

        st.markdown("**Cấu hình chung cho các bài**")
        c1, c2, c3 = st.columns(3)
        with c1:
            split_difficulty = st.selectbox("Độ khó", ["Dễ", "Trung bình", "Khó"], index=1, key="split_difficulty")
            split_tests = st.number_input("Số test", 1, 100, 20, key="split_tests")
        with c2:
            split_seed = st.number_input("Seed", 0, 2_147_483_647, 2026, key="split_seed")
            split_tl = st.number_input("Time limit mặc định (ms)", 100, 10000, 1000, step=100, key="split_tl")
        with c3:
            split_ml = st.number_input("Memory limit mặc định (MB)", 16, 1024, 256, step=16, key="split_ml")
        split_extra = st.text_area("Yêu cầu bổ sung (áp dụng cho mọi bài)", height=70, key="split_extra")
        split_verify = st.checkbox(
            "🧪 Tự kiểm chứng từng bài sau khi sinh", value=HAS_COMPILER, disabled=not HAS_COMPILER,
            help=AUTO_VERIFY_HELP, key="split_verify",
        )

        chosen = edited[edited["Chọn"].fillna(False).astype(bool)]
        submit_cols = st.columns([3, 1])
        if submit_cols[0].button(
            f"➕ Đưa {len(chosen)} bài đã chọn vào hàng đợi", type="primary",
            use_container_width=True, disabled=chosen.empty,
        ):
            try:
                if not effective_key:
                    raise ValueError("Chưa cấu hình API key.")
                ensure_vision_model(model, doc_pages)
                planned, seen = [], set()
                for row_no, row in enumerate(chosen.to_dict("records"), start=1):
                    label = f"Dòng {row_no}"
                    try:
                        code = validate_problem_code(str(row.get("Mã bài") or ""))
                        if code.upper() in seen:
                            raise ValueError(f"mã {code} bị trùng.")
                        seen.add(code.upper())
                        page_numbers = parse_pages(row.get("Trang") or "", len(doc_pages))
                        if len(page_numbers) > MAX_IMAGES:
                            raise ValueError(f"tối đa {MAX_IMAGES} trang mỗi bài.")
                        tl, ml = row.get("TL (ms)"), row.get("ML (MB)")
                        row_options = GenerationOptions(
                            difficulty=split_difficulty, test_count=int(split_tests), seed=int(split_seed),
                            time_limit_ms=int(split_tl if pd.isna(tl) else tl),
                            memory_limit_mb=int(split_ml if pd.isna(ml) else ml),
                            extra_requirements=split_extra, auto_verify=bool(split_verify and HAS_COMPILER),
                        )
                    except ValueError as exc:
                        raise ValueError(f"{label}: {exc}") from exc
                    idea = build_split_idea(
                        code, str(row.get("Tiêu đề") or ""), str(row.get("Tóm tắt") or ""),
                        page_numbers, split_extra,
                    )
                    planned.append((idea, code, row_options, [doc_pages[p - 1] for p in page_numbers]))
                for idea, code, row_options, row_images in planned:
                    submit_generation(idea, code, row_options, effective_key, base_url, model, row_images)
                st.session_state.split_submitted = [code for _, code, _, _ in planned]
                st.session_state.pop("split", None)
                st.session_state.pop("split_editor", None)
                st.rerun()
            except (ValueError, GenerationError) as exc:
                st.error(str(exc))
        if submit_cols[1].button("🗑️ Bỏ kết quả tách", use_container_width=True):
            st.session_state.pop("split", None)
            st.session_state.pop("split_editor", None)
            st.rerun()

elif page == PAGE_THEMIS:
    import datetime
    from pathlib import Path

    import pandas as pd

    st.subheader("Tạo contest Themis")
    st.info(
        "Chọn các bài đã sinh, app tạo folder contest đúng cấu trúc Themis: Problem/<MÃ>/ (Settings.cfg và "
        f"các test 001, 002...) và Participant/{JURY_DIR}/ chứa lời giải từng bài. Bài đã kiểm chứng dùng bộ "
        "test đã kiểm chứng; bài chưa kiểm chứng sẽ chạy generator của phiên bản mới nhất khi tạo contest."
    )
    rows = []
    for job in list_jobs(500):
        if job["status"] != "completed" or not job["revision_count"]:
            continue
        latest = get_revisions(job["id"])[0]
        verified = verification_for_revision(int(latest["id"]))
        job_options = get_options(job["id"])
        report = json.loads(verified["report_json"]) if verified and verified.get("report_json") else {}
        has_verified_tests = bool(verified and verified["tests_zip"])
        rows.append({
            "Chọn": False,
            "Mã bài": job["problem_code"],
            "Phiên bản": latest["version"],
            "Kiểm chứng": verify_badge(job) or "—",
            "Nguồn test": (f"🧪 Đã kiểm chứng ({report.get('final_tests', '?')} test)" if has_verified_tests
                           else f"⚙️ Generator ({job_options.test_count} test)"),
            "TL (ms)": job_options.time_limit_ms,
            "ML (MB)": job_options.memory_limit_mb,
            "Điểm": DEFAULT_POINTS,
            "Tạo lúc": job["created_at"][:16],
            "_job": job["id"],
            "_revision": int(latest["id"]),
            "_output_kind": report.get("output_kind") or ("custom" if verified is None and
                                                          get_revision(int(latest["id"]))[1].checker_code.strip()
                                                          else ""),
        })
    if not rows:
        st.caption("Chưa có bài nào sinh xong.")
        st.stop()
    table = pd.DataFrame(rows)
    edited = st.data_editor(
        table, key="themis_editor", use_container_width=True, hide_index=True,
        column_order=["Chọn", "Mã bài", "Phiên bản", "Kiểm chứng", "Nguồn test", "TL (ms)", "ML (MB)", "Điểm",
                      "Tạo lúc"],
        disabled=["Mã bài", "Phiên bản", "Kiểm chứng", "Nguồn test", "Tạo lúc"],
        column_config={
            "Chọn": st.column_config.CheckboxColumn(width="small"),
            "TL (ms)": st.column_config.NumberColumn(min_value=100, max_value=10000, step=100, width="small"),
            "ML (MB)": st.column_config.NumberColumn(min_value=16, max_value=4096, step=16, width="small"),
            "Điểm": st.column_config.NumberColumn(
                min_value=0.01, max_value=1000, step=0.5, width="small",
                help="Tổng điểm của bài; điểm mỗi test = Điểm / số test.",
            ),
        },
    )
    chosen = edited[edited["Chọn"].fillna(False).astype(bool)]

    default_parent = os.getenv("BNOJ_THEMIS_DIR") or str(Path("generated") / "themis")
    name_col, dir_col = st.columns([1, 2])
    contest_name = name_col.text_input("Tên contest", value=f"Contest_{datetime.date.today():%Y%m%d}")
    parent_dir = dir_col.text_input(
        "Thư mục chứa contest", value=default_parent,
        help="Contest được tạo ở <thư mục này>/<tên contest>. Đặt BNOJ_THEMIS_DIR trong .env để đổi mặc định.",
    )
    io_col, eval_col = st.columns([1, 2])
    file_io = io_col.checkbox(
        "Đọc/ghi file <MÃ>.INP / <MÃ>.OUT", value=True,
        help="Như các kỳ thi HSG. Lời giải Jury được tự thêm freopen (chỉ khi có file input). "
             "Bỏ chọn để dùng stdin/stdout.",
    )
    evaluator = eval_col.text_input("Trình chấm (EvaluatorName)", value=DEFAULT_EVALUATOR)
    special = chosen[chosen["_output_kind"].isin(["float", "custom"])]
    make_checkers = True
    if not special.empty:
        make_checkers = st.checkbox(
            "🧩 Tạo checker riêng cho bài " + ", ".join(special["Mã bài"]) + " (trình chấm C7External)",
            value=True,
            help="Bài có nhiều đáp án đúng hoặc output số thực. AI chuyển checker Python đã kiểm chứng sang C++ "
                 "(testlib, giao thức Themis); bản C++ phải cho cùng kết luận với checker Python trên mọi test và "
                 "các output bị làm hỏng, rồi được biên dịch thành Check<MÃ>.exe. Cần g++ và API key; kết quả "
                 "được lưu lại để lần sau không phải tạo lại.",
        )
        if not make_checkers:
            st.warning("Không có checker riêng, trình chấm so từng dòng/từ của Themis sẽ chấm sai các bài này.")

    if st.button(f"🏗️ Tạo contest với {len(chosen)} bài đã chọn", type="primary", disabled=chosen.empty):
        try:
            problems = []
            progress = st.progress(0.0, text="Đang chuẩn bị test...")
            for index, row in enumerate(chosen.to_dict("records"), start=1):
                found = get_revision(int(row["_revision"]))
                if not found:
                    raise ValueError(f"Không tìm thấy phiên bản của bài {row['Mã bài']}.")
                _, package = found
                code = row["Mã bài"]
                verified = verification_for_revision(int(row["_revision"]))
                if verified and verified["tests_zip"]:
                    tests_zip = verified["tests_zip"]
                else:
                    job_options = get_options(row["_job"])
                    progress.progress((index - 1) / len(chosen), text=f"Đang chạy generator bài {code}...")
                    try:
                        tests_zip = run_generator(package.generator_code, code, job_options.test_count,
                                                  job_options.seed)
                    except GeneratorError as exc:
                        raise ValueError(f"Generator bài {code} lỗi: {exc}") from exc
                tests = tests_from_zip(tests_zip)
                checker = None
                kind = row["_output_kind"]
                if make_checkers and kind in ("float", "custom"):
                    report = json.loads(verified["report_json"]) if verified and verified.get("report_json") else {}
                    epsilon = float(report.get("epsilon") or 1e-6)
                    text_tests = [(i.decode("utf-8", "replace"), o.decode("utf-8", "replace")) for i, o in tests]
                    key = fingerprint(kind, epsilon, package.checker_code, text_tests)
                    cached = get_themis_checker(int(row["_revision"]), key)
                    if cached:
                        checker = ThemisChecker(cached["kind"], cached["source"], cached["exe"], cached["summary"])
                    else:
                        step = (index - 1) / len(chosen)
                        try:
                            checker = build_themis_checker(
                                code, kind, text_tests, epsilon=epsilon, python_checker=package.checker_code,
                                statement=package.statement_markdown,
                                llm=(lambda system, user, **kw: call_json(system, user, effective_key, base_url,
                                                                          model, **kw)) if effective_key else None,
                                progress=lambda message, step=step: progress.progress(step, text=message),
                            )
                        except CheckerBuildError as exc:
                            raise ValueError(f"Chưa tạo được checker cho bài {code}: {exc}") from exc
                        save_themis_checker(int(row["_revision"]), key, checker.kind, checker.source, checker.exe,
                                            checker.summary)
                problems.append(ThemisProblem(
                    code=code, solution_code=package.solution_code, tests=tests,
                    time_limit_ms=int(row["TL (ms)"]), memory_limit_mb=int(row["ML (MB)"]),
                    points=float(row["Điểm"]), checker=checker,
                ))
                progress.progress(index / len(chosen), text=f"Đã chuẩn bị bài {code}")
            files = build_contest(problems, file_io=file_io, evaluator=evaluator.strip() or DEFAULT_EVALUATOR)
            target = write_contest(files, parent_dir, contest_name)
            st.session_state.themis_result = {
                "path": str(target), "name": target.name, "zip": zip_contest(files, target.name),
                "summary": [(p.code, len(p.tests), p.points) for p in problems],
                "checkers": [(p.code, p.checker.summary) for p in problems if p.checker],
            }
        except ValueError as exc:
            st.error(str(exc))
        except OSError as exc:
            st.error(f"Không ghi được folder contest: {exc}")
    if result := st.session_state.get("themis_result"):
        st.success(f"Đã tạo contest tại: {result['path']}")
        st.write(" · ".join(f"**{code}**: {count} test, {points:g} điểm" for code, count, points in result["summary"]))
        for code, summary in result.get("checkers", []):
            st.info(f"🧩 **Check{code}.exe** (C7External): {summary}")
        st.download_button(
            "⬇️ Tải contest dạng ZIP", result["zip"], file_name=f"{result['name']}.zip", mime="application/zip",
        )

else:
    jobs = list_jobs()
    st.subheader("Lịch sử kết quả")
    refresh_col, filter_col = st.columns([1, 3])
    with refresh_col:
        if st.button("🔄 Làm mới", use_container_width=True):
            st.rerun()
    with filter_col:
        statuses = st.multiselect(
            "Trạng thái", ["completed", "running", "queued", "failed"],
            default=["completed", "running", "queued", "failed"],
            format_func=status_text,
        )
    visible = [job for job in jobs if job["status"] in statuses]
    if not visible:
        st.info("Không có truy vấn phù hợp.")
        st.stop()

    labels = {
        job["id"]: (f"{job['problem_code']}{' 🖼️' if job['image_count'] else ''} — {status_text(job['status'])}"
                    + (f" — {verify_badge(job)}" if verify_badge(job) else "") + f" — {job['created_at'][:19]}")
        for job in visible
    }
    selected_job_id = st.selectbox("Chọn lần chạy", list(labels), format_func=labels.get)
    job = get_job(selected_job_id)
    if not job:
        st.error("Không tìm thấy lần chạy.")
        st.stop()
    job_images = get_job_images(selected_job_id)
    code_col, rename_col = st.columns([3, 1], vertical_alignment="bottom")
    with code_col:
        new_code = st.text_input(
            "Mã bài", value=job["problem_code"], key=f"code_{selected_job_id}",
            help="Mã bài do AI đọc từ đề có thể sai; sửa ở đây. Áp dụng cho tên file test và ZIP.",
        )
    with rename_col:
        if st.button("✏️ Đổi mã bài", use_container_width=True, disabled=new_code.strip() == job["problem_code"]):
            try:
                set_problem_code(selected_job_id, validate_problem_code(new_code))
                st.session_state.tests_zip = {}  # bộ test cũ mang tên file theo mã cũ
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with st.expander("Yêu cầu ban đầu"):
        if job["idea"].strip():
            st.write(job["idea"])
        if job_images:
            st.image([img.data for img in job_images], caption=[img.name for img in job_images], width=320)
        st.caption(f"Model: {job['model']}")
        st.json(get_options(selected_job_id).model_dump())
    if job["status"] == "failed":
        st.error(job["error"] or "Tác vụ thất bại.")
    if job["status"] in ("queued", "running"):
        st.info("Truy vấn vẫn đang xử lý. Bấm Làm mới để cập nhật.")
        st.stop()

    revisions = get_revisions(selected_job_id)
    if not revisions:
        st.warning("Lần chạy này chưa có kết quả.")
        st.stop()
    revision_labels = {
        row["id"]: f"Phiên bản {row['version']} — {row['change_note']} — {row['created_at'][:19]}"
        for row in revisions
    }
    revision_id = st.selectbox("Phiên bản", list(revision_labels), format_func=revision_labels.get)
    revision_row, package = get_revision(int(revision_id))  # type: ignore[misc]
    load_editor(int(revision_id), package)
    tokens = []
    if revision_row.get("prompt_tokens") is not None:
        tokens.append(f"input: {revision_row['prompt_tokens']}")
    if revision_row.get("completion_tokens") is not None:
        tokens.append(f"output: {revision_row['completion_tokens']}")
    if tokens:
        st.caption("Token API của phiên bản này — " + ", ".join(tokens))

    statement_tab, solution_tab, generator_tab, preview_tab = st.tabs(
        ["Đề bài", "Lời giải", "Generator", "Preview Markdown"]
    )
    with statement_tab:
        st.text_input("Tiêu đề", key="edit_title")
        st.text_area("Markdown BNOJ", height=500, key="edit_statement")
    with solution_tab:
        st.text_area("Giải thích", height=220, key="edit_explanation")
        st.text_area("Code C++17", height=420, key="edit_solution")
    with generator_tab:
        st.text_area("Generator Python", height=600, key="edit_generator")
        verify_files = st.session_state.get("edit_verify_files", {})
        for field_name, label in (
            ("test_generator_code", "Generator test 4 chiến lược (từ kiểm chứng)"),
            ("validator_code", "Validator được chọn"),
            ("brute_code", "Lời giải trâu (brute)"),
            ("checker_code", "Checker (bài nhiều đáp án)"),
        ):
            if verify_files.get(field_name):
                with st.expander(label):
                    st.code(verify_files[field_name], language="python")
    with preview_tab:
        st.markdown(st.session_state.edit_statement)

    st.subheader("Lưu hoặc nhờ AI sửa chi tiết")
    manual_col, ai_col = st.columns(2)
    with manual_col:
        st.markdown("**Lưu chỉnh sửa thủ công**")
        manual_note = st.text_input("Ghi chú phiên bản", value="Chỉnh sửa thủ công")
        if st.button("💾 Lưu thành phiên bản mới", use_container_width=True):
            try:
                new_id = add_revision(selected_job_id, package_from_editor(), manual_note)
                st.session_state.loaded_revision = None
                st.success(f"Đã lưu phiên bản mới (revision ID {new_id}).")
                st.rerun()
            except ValueError as exc:
                st.error(f"Nội dung chưa hợp lệ: {exc}")
    with ai_col:
        st.markdown("**Sửa có mục tiêu bằng AI**")
        selected_fields = st.multiselect(
            "Chỉ gửi/sửa các phần này",
            list(FIELD_LABELS),
            default=["statement_markdown"],
            format_func=FIELD_LABELS.get,
        )
        instruction = st.text_area(
            "Yêu cầu sửa", height=100,
            placeholder="Ví dụ: sửa ràng buộc n thành 10^9 và cập nhật ví dụ thứ hai.",
        )
        send_images = False
        if job_images:
            send_images = st.checkbox(
                f"Gửi kèm {len(job_images)} ảnh đề gốc để đối chiếu",
                help="Tốn thêm tối đa ~1024 token input mỗi ảnh. Chỉ bật khi cần so với đề gốc.",
            )
        st.caption("Các phần không chọn không được gửi lên API và được giữ nguyên.")
        if st.button("🪄 Sửa và lưu phiên bản mới", type="primary", use_container_width=True):
            try:
                if len(instruction.strip()) < 5:
                    raise ValueError("Hãy mô tả chi tiết cần sửa.")
                current = package_from_editor()
                with st.spinner("Đang gửi đúng các phần đã chọn..."):
                    refined, usage = refine_package(
                        current, selected_fields, instruction, job["problem_code"],
                        effective_key, base_url, model,
                        job_images if send_images else None,
                    )
                add_revision(
                    selected_job_id, refined, instruction,
                    usage.get("prompt_tokens"), usage.get("completion_tokens"),
                )
                st.session_state.loaded_revision = None
                st.success("Đã tạo phiên bản tinh chỉnh mới.")
                st.rerun()
            except (ValueError, GenerationError) as exc:
                st.error(str(exc))

    options = get_options(selected_job_id)

    st.subheader("🧪 Kiểm chứng kiểu AutoCode")
    st.caption(
        "Validator (chọn 1/3 ứng viên bằng 40 input mẫu) → sinh test 4 chiến lược small/random/extreme/tle → "
        "lọc & khử trùng → đối chiếu std với lời giải trâu → LLM phân xử và sửa khi lệch (tối đa 2 vòng) → "
        "đóng gói test với output từ std đã kiểm chứng. Kết quả lưu thành phiên bản mới."
    )
    verification = latest_verification(selected_job_id)
    busy = bool(verification and verification["status"] in ("queued", "running"))
    compiler = find_cpp_compiler()
    if not compiler:
        st.warning("Không tìm thấy g++/clang++ trên máy nên chưa thể kiểm chứng. Cài MinGW-w64 hoặc đặt biến BNOJ_CXX.")
    verify_col, verify_refresh_col = st.columns([3, 1])
    with verify_col:
        if st.button(
            "🧪 Kiểm chứng phiên bản đang xem", type="primary", use_container_width=True,
            disabled=busy or not compiler or not effective_key,
        ):
            try:
                submit_verification(
                    selected_job_id, int(revision_id), package_from_editor(), job["problem_code"],
                    options, effective_key, base_url, model,
                )
                st.rerun()
            except ValueError as exc:
                st.error(f"Nội dung chưa hợp lệ: {exc}")
    with verify_refresh_col:
        if st.button("🔄 Làm mới", key="verify_refresh", use_container_width=True):
            st.rerun()

    if verification:
        if busy:
            st.info(f"Đang kiểm chứng (bắt đầu từ phiên bản ID {verification['source_revision_id']}): "
                    f"{verification['progress'] or 'đang chờ...'} — thường mất 2–5 phút.")
        elif verification["status"] == "failed":
            st.error("Kiểm chứng bị lỗi: " + (verification["error"] or "không rõ"))
        else:
            report = json.loads(verification["report_json"] or "{}")
            st.markdown(f"**Kết quả gần nhất: {VERDICT_TEXT.get(report.get('verdict'), report.get('verdict'))}** · "
                        f"token input {report.get('prompt_tokens')}, output {report.get('completion_tokens')}")
            for stage in report.get("stages", []):
                detail = stage["detail"].replace("\n", "  \n")  # xuống dòng thật trong Markdown
                st.markdown(f"{STAGE_ICON.get(stage['status'], '•')} **{stage['name']}** — {detail}")
            for repair in report.get("repairs", []):
                st.markdown(f"🔧 {repair}")
            recommended_tl = report.get("recommended_time_limit_ms") or 0
            if recommended_tl and recommended_tl != options.time_limit_ms:
                tl_col, tl_button_col = st.columns([3, 1], vertical_alignment="center")
                tl_col.markdown(f"⏱️ TL đang đặt **{options.time_limit_ms} ms**, TL đề xuất **{recommended_tl} ms** "
                                "(2.5 × thời gian std lâu nhất, đo trên máy này).")
                if tl_button_col.button("Áp dụng TL đề xuất", use_container_width=True):
                    set_job_options(selected_job_id, options.model_copy(update={"time_limit_ms": recommended_tl}))
                    st.rerun()
            content_issues = [issue for issue in report.get("fidelity_issues") or []
                              if issue.startswith("major") and "[so ví dụ]" not in issue]
            if content_issues and job_images:
                fix_col, fix_button_col = st.columns([3, 1], vertical_alignment="center")
                fix_col.markdown(f"📄 Đề viết lại có **{len(content_issues)} sai khác lớn** so với đề gốc "
                                 "(ví dụ chép sai đã được tự sửa). Có thể nhờ AI sửa phần đề theo ảnh gốc.")
                if fix_button_col.button("🪄 Nhờ AI sửa đề theo đề gốc", use_container_width=True,
                                         disabled=not effective_key):
                    instruction = ("Sửa đề cho khớp tuyệt đối với đề gốc trong ảnh đính kèm, chỉ sửa các sai khác "
                                   "sau, giữ nguyên mọi phần khác:\n"
                                   + "\n".join(f"- {issue.split(': ', 1)[-1]}" for issue in content_issues))
                    try:
                        with st.spinner("Đang gửi phần đề và ảnh gốc để sửa..."):
                            fixed, usage = refine_package(
                                package_from_editor(), ["statement_markdown"], instruction,
                                job["problem_code"], effective_key, base_url, model, job_images,
                            )
                        add_revision(selected_job_id, fixed, "Sửa đề theo đề gốc (từ kiểm chứng)",
                                     usage.get("prompt_tokens"), usage.get("completion_tokens"))
                        st.session_state.loaded_revision = None
                        st.success("Đã lưu phiên bản đề đã sửa. Nên chạy kiểm chứng lại cho phiên bản mới.")
                        st.rerun()
                    except (ValueError, GenerationError) as exc:
                        st.error(str(exc))
            if verification["result_revision_id"]:
                st.caption(f"Đã lưu thành revision ID {verification['result_revision_id']} — chọn ở ô Phiên bản "
                           "để xem lời giải đã sửa, brute, validator, generator và tải bộ test đã kiểm chứng.")
            mutants = report.get("mutants") or []
            if mutants:
                with st.expander(f"Lời giải sai điển hình dùng để đo độ mạnh bộ test ({len(mutants)})"):
                    status_label = {"killed": "✅ bị bắt", "survived": "⚠️ lọt qua", "compile_error": "— lỗi biên dịch"}
                    st.dataframe(
                        [{"Mutant": m["name"], "Kết quả": status_label.get(m["status"], m["status"]),
                          "Số test bắt (dừng khi đủ 3)": m["killed_by"], "Bị bắt trong bộ cuối": m["killed_in_final"],
                          "Lỗi cài vào": m["bug"]} for m in mutants],
                        use_container_width=True, hide_index=True,
                    )
                    st.caption("Mutant 'lọt qua' có thể do bộ test còn yếu, hoặc lời giải đó thực ra tương đương "
                               "lời giải đúng. Xem code để quyết định.")
                    for m in mutants:
                        if m["status"] == "survived" and m.get("code"):
                            st.markdown(f"**{m['name']}** — {m['bug']}")
                            st.code(m["code"], language="cpp")
            with st.expander("Chi tiết từng chiến lược và nhật ký"):
                st.json({"strategies": report.get("strategies"), "log": report.get("log")})

    st.subheader("Bộ test và tải xuống")
    test_key = int(revision_id)
    verified = verification_for_revision(int(revision_id))
    if verified and verified["tests_zip"] and test_key not in st.session_state.tests_zip:
        st.session_state.tests_zip[test_key] = retarget_tests_zip(verified["tests_zip"], job["problem_code"])
    if verified:
        st.success(f"Phiên bản này đã qua kiểm chứng ({VERDICT_TEXT.get(verified['verdict'], verified['verdict'])}); "
                   "ZIP dùng bộ test đã kiểm chứng.")
    action_col, download_col = st.columns(2)
    with action_col:
        if st.button("▶️ Chạy generator phiên bản đang xem", use_container_width=True):
            try:
                edited = package_from_editor()
                with st.spinner("Đang chạy generator trong thư mục tạm..."):
                    st.session_state.tests_zip[test_key] = run_generator(
                        edited.generator_code, job["problem_code"], options.test_count, options.seed
                    )
                st.success(f"Đã tạo và kiểm tra đủ {options.test_count} test.")
            except (ValueError, GeneratorError) as exc:
                st.error(str(exc))
    with download_col:
        try:
            archive = build_source_zip(
                package_from_editor(), job["problem_code"],
                st.session_state.tests_zip.get(test_key),
            )
            st.download_button(
                "⬇️ Tải ZIP" + (" đầy đủ" if test_key in st.session_state.tests_zip else " mã nguồn"),
                archive, file_name=f"{job['problem_code']}_v{revision_row['version']}.zip",
                mime="application/zip", use_container_width=True,
            )
        except ValueError as exc:
            st.error(f"Chưa thể đóng gói: {exc}")
