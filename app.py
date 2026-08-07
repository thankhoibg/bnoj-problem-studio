from __future__ import annotations

from dotenv import load_dotenv
import streamlit as st

from bnoj_app.artifacts import GeneratorError, build_source_zip, run_generator
from bnoj_app.deepseek import GenerationError, FIELD_LABELS, load_api_config, refine_package
from bnoj_app.jobs import submit_generation
from bnoj_app.models import GenerationOptions, ProblemPackage, validate_problem_code
from bnoj_app.storage import (
    add_revision, get_job, get_options, get_revision, get_revisions, init_db, list_jobs,
)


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
    page = st.radio("Điều hướng", ["Tạo truy vấn", "Lịch sử kết quả"])
    st.header("Cấu hình DeepSeek")
    base_url = st.text_input("Base URL", value=default_base_url)
    model = st.text_input("Model", value=default_model)
    manual_key = st.text_input("API key", type="password", help="Không được lưu vào lịch sử/SQLite.")
    effective_key = manual_key or api_key
    st.caption("API key: " + ("đã cấu hình ✅" if effective_key else "chưa cấu hình ⚠️"))
    st.warning("Hãy xem lại generator trước khi chạy code do AI sinh.")


def status_text(status: str) -> str:
    return {
        "queued": "⏳ Đang chờ", "running": "🔄 Đang chạy",
        "completed": "✅ Hoàn tất", "failed": "❌ Lỗi",
    }.get(status, status)


def load_editor(revision_id: int, package: ProblemPackage) -> None:
    if st.session_state.get("loaded_revision") == revision_id:
        return
    st.session_state.loaded_revision = revision_id
    st.session_state.edit_title = package.title
    st.session_state.edit_statement = package.statement_markdown
    st.session_state.edit_explanation = package.solution_explanation
    st.session_state.edit_solution = package.solution_code
    st.session_state.edit_generator = package.generator_code


def package_from_editor() -> ProblemPackage:
    return ProblemPackage(
        title=st.session_state.edit_title,
        statement_markdown=st.session_state.edit_statement,
        solution_explanation=st.session_state.edit_explanation,
        solution_code=st.session_state.edit_solution,
        generator_code=st.session_state.edit_generator,
    )


if page == "Tạo truy vấn":
    st.subheader("Tạo truy vấn mới")
    st.info("Sau khi đưa vào hàng đợi, bạn có thể nhập bài tiếp theo ngay. Tối đa 3 truy vấn gọi API đồng thời.")
    with st.form("generation_form", clear_on_submit=False):
        idea = st.text_area(
            "Ý tưởng bài toán", height=180,
            placeholder="Ví dụ: Cho số nguyên dương n, kiểm tra tổng chữ số...",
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
        submitted = st.form_submit_button("➕ Thêm vào hàng đợi", type="primary", use_container_width=True)
    if submitted:
        try:
            code = validate_problem_code(problem_code)
            if len(idea.strip()) < 15:
                raise ValueError("Mô tả ý tưởng cần ít nhất 15 ký tự.")
            if not effective_key:
                raise ValueError("Chưa cấu hình API key.")
            options = GenerationOptions(
                difficulty=difficulty, test_count=int(test_count), seed=int(seed),
                time_limit_ms=int(time_limit), memory_limit_mb=int(memory_limit),
                extra_requirements=extra,
            )
            job_id = submit_generation(
                idea, code, options, effective_key, base_url, model
            )
            st.success(f"Đã thêm truy vấn {code} vào hàng đợi (ID: {job_id}). Bạn có thể tạo truy vấn tiếp theo.")
        except ValueError as exc:
            st.error(str(exc))

    st.subheader("Trạng thái gần đây")
    if st.button("🔄 Làm mới trạng thái"):
        st.rerun()
    recent = list_jobs(8)
    if not recent:
        st.caption("Chưa có truy vấn nào.")
    for job in recent:
        st.write(f"**{job['problem_code']}** · {status_text(job['status'])} · {job['revision_count']} phiên bản · `{job['id']}`")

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
        job["id"]: f"{job['problem_code']} — {status_text(job['status'])} — {job['created_at'][:19]}"
        for job in visible
    }
    selected_job_id = st.selectbox("Chọn lần chạy", list(labels), format_func=labels.get)
    job = get_job(selected_job_id)
    if not job:
        st.error("Không tìm thấy lần chạy.")
        st.stop()
    with st.expander("Yêu cầu ban đầu"):
        st.write(job["idea"])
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

    st.subheader("Bộ test và tải xuống")
    options = get_options(selected_job_id)
    test_key = int(revision_id)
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
