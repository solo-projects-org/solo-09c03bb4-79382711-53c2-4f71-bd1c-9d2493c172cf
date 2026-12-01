"""Flask application factory: web UI and JSON API.

查询类接口只读取已发布结果表（``monthly_results`` 等），且每个请求的
全部读取都在同一个只读快照事务内完成：

* 重算事务未提交时，查询始终读到完整的上一版结果（WAL 快照隔离）；
* 结果行、基准月、生效版号、版本历史与「当前」标记来自同一个已提交状态；
* 只读事务不占用进程级写锁，不会阻塞发布，查询尚未读完也能提交发布。

总览（``/``）与月度明细（``/months/<month>``）通过 ``version_id``
查询参数沿用所查版号，两个页面之间来回切换不会跳回当前版。
"""

from __future__ import annotations

import json
from typing import Any

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for, flash

from . import services
from .db import connect, init_db, read_transaction
from .services import ValidationError


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "yield-comparison-demo"

    # 幂等建表只在应用启动时执行一次，避免每次请求都争抢写锁
    # （重算发布进行中到达的查询因此不会被建表 DDL 阻塞）。
    init_db()

    def _conn():
        return connect()

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        requested = request.args.get("version_id", type=int)
        conn = _conn()
        try:
            # 同一只读快照：基准月、结果行、生效版号、历史列表、当前标记
            # 全部来自同一个已提交状态；重算未提交时读到完整的上一版。
            with read_transaction(conn):
                current_vid = services.current_version_id(conn)
                vid = services.resolve_version_id(conn, requested)
                if vid is not None and not services.version_exists(conn, vid):
                    # 显式回查了不存在的版号：给出提示并回退到当前生效版
                    vid = None
                    missing_vid = requested
                else:
                    missing_vid = None
                rows = services.list_published_months(conn, vid) if vid is not None else []
                versions = services.list_versions(conn)
                # 基准月必须对应所查版本（取自该不可变版本自身的记录），
                # 而不是会随后续发布变化的全局 baseline 配置。
                if rows:
                    baseline = rows[0]["baseline_month"]
                elif vid is None:
                    baseline = services.get_baseline_month(conn)
                else:
                    baseline = None
            return render_template(
                "index.html",
                rows=rows,
                versions=versions,
                baseline=baseline,
                current_vid=current_vid,
                viewed_vid=vid,
                missing_vid=missing_vid,
            )
        finally:
            conn.close()

    @app.get("/months/<month>")
    def month_detail(month: str):
        requested = request.args.get("version_id", type=int)
        conn = _conn()
        try:
            with read_transaction(conn):
                current_vid = services.current_version_id(conn)
                vid = services.resolve_version_id(conn, requested)
                if vid is None or not services.version_exists(conn, vid):
                    abort(404)
                data = services.get_published_month(conn, month, vid)
                if data is None:
                    abort(404)
                # 总览与明细来回切换时沿用所查版号
                return render_template(
                    "month.html",
                    data=data,
                    current_vid=current_vid,
                    viewed_vid=vid,
                )
        finally:
            conn.close()

    @app.get("/reports")
    def reports_page():
        conn = _conn()
        try:
            month = request.args.get("month") or None
            rows = services.list_raw_reports(conn, month)
            months = services.distinct_months(conn)
            baseline = services.get_baseline_month(conn)
            return render_template(
                "reports.html", rows=rows, months=months,
                selected_month=month, baseline=baseline,
            )
        finally:
            conn.close()

    @app.post("/publish")
    def publish_form():
        """网页表单发布：records 为 JSON 文本，支持批量更正。"""
        baseline_month = (request.form.get("baseline_month") or "").strip() or None
        raw_text = request.form.get("records", "").strip()
        note = request.form.get("note", "").strip()
        try:
            records = json.loads(raw_text) if raw_text else []
            if not isinstance(records, list):
                raise ValidationError("records 必须是 JSON 数组")
        except json.JSONDecodeError as exc:
            flash(f"records 不是合法 JSON：{exc}", "error")
            return redirect(url_for("reports_page"))

        conn = _conn()
        try:
            vid = services.publish(
                conn, records,
                baseline_month=baseline_month,
                note=note or "网页表单发布",
            )
            flash(f"发布成功：版本 v{vid}，更正 {len(records)} 条报数已与新结果同时生效", "ok")
        except ValidationError as exc:
            # 事务已回滚：原数据、原结果、当前指针均保持不变，沿用原版
            flash(f"发布失败，已回滚，沿用原数据和结果：{exc}", "error")
        finally:
            conn.close()
        # 新打开（不带版号）的总览查询最新已提交版
        return redirect(url_for("index"))

    # ------------------------------------------------------------------- API
    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    @app.get("/api/baseline")
    def api_baseline():
        conn = _conn()
        try:
            with read_transaction(conn):
                return jsonify(
                    baseline_month=services.get_baseline_month(conn),
                    current_version_id=services.current_version_id(conn),
                )
        finally:
            conn.close()

    @app.get("/api/results")
    def api_results():
        """直接取当前（或指定）已发布版本，不做即时计算。"""
        requested = request.args.get("version_id", type=int)
        conn = _conn()
        try:
            with read_transaction(conn):
                # 指针解析与结果行读取在同一快照内：未指定版号时
                # current_version_id 必然与结果行携带的 version_id 一致。
                current_vid = services.current_version_id(conn)
                vid = services.resolve_version_id(conn, requested)
                if vid is not None and not services.version_exists(conn, vid):
                    return jsonify(
                        error=f"版本 v{vid} 不存在",
                        current_version_id=current_vid,
                        results=[],
                    ), 404
                rows = services.list_published_months(conn, vid) if vid is not None else []
                return jsonify({
                    "current_version_id": current_vid,
                    "version_id": vid,
                    "results": [dict(r) for r in rows],
                })
        finally:
            conn.close()

    @app.get("/api/results/<month>")
    def api_result_month(month: str):
        requested = request.args.get("version_id", type=int)
        conn = _conn()
        try:
            with read_transaction(conn):
                vid = services.resolve_version_id(conn, requested)
                if vid is None or not services.version_exists(conn, vid):
                    return jsonify(error="该月份在指定版本中没有已发布结果"), 404
                data = services.get_published_month(conn, month, vid)
                if data is None:
                    return jsonify(error="该月份在指定版本中没有已发布结果"), 404
                return jsonify({
                    "header": dict(data["header"]),
                    "lines": [dict(r) for r in data["lines"]],
                    "details": [dict(r) for r in data["details"]],
                })
        finally:
            conn.close()

    @app.get("/api/versions")
    def api_versions():
        conn = _conn()
        try:
            with read_transaction(conn):
                return jsonify(versions=[dict(r) for r in services.list_versions(conn)])
        finally:
            conn.close()

    @app.get("/api/reports")
    def api_reports():
        conn = _conn()
        try:
            month = request.args.get("month") or None
            return jsonify(reports=[dict(r) for r in services.list_raw_reports(conn, month)])
        finally:
            conn.close()

    @app.post("/api/publish")
    def api_publish():
        payload: Any = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="请求体必须是 JSON 对象"), 400
        records = payload.get("records", [])
        if not isinstance(records, list):
            return jsonify(error="records 必须是数组"), 400
        baseline_month = payload.get("baseline_month")
        note = str(payload.get("note", "API 发布"))
        conn = _conn()
        try:
            vid = services.publish(
                conn, records,
                baseline_month=baseline_month, note=note,
            )
        except ValidationError as exc:
            # 事务已回滚；明确返回旧版本仍在生效
            return jsonify(
                error=str(exc),
                rolled_back=True,
                current_version_id=services.current_version_id(conn),
            ), 400
        finally:
            conn.close()
        return jsonify(version_id=vid, corrected_count=len(records)), 201

    @app.errorhandler(404)
    def not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify(error="not found"), 404
        return render_template("404.html"), 404

    return app
