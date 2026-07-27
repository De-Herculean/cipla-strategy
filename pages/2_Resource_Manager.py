from __future__ import annotations

import uuid
from datetime import datetime

import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.config_manager import load_resources, save_resources
from utils.category_classifier import classify_resource, folder_for_category
from utils.file_utils import store_new_version, list_versions, extract_text, chunk_text
from utils.gemini_client import embed_texts
from utils.web_fetcher import fetch_url_text, FetchError
from utils.seed_resources import seed_starter_resources, is_seeded, SEED_MANIFEST
from vector_db.store import KnowledgeStore

st.set_page_config(page_title="Resource Manager — Cipla Strategy Copilot", page_icon="🗂️", layout="wide")
init_session_state()
render_sidebar_status()

st.title("🗂️ Resource Manager")
st.caption("Build the Knowledge Intelligence Layer that every AI agent draws on.")

SOURCE_TYPES = [
    "Website", "Research Paper", "PDF", "Annual Report", "Investor Presentation",
    "Excel", "CSV", "PowerPoint", "Word", "API", "Government Website",
    "Medical Journal", "Clinical Guidelines", "News Feed",
]
LIVE_FETCH_TYPES = {"Website", "Government Website", "News Feed", "API"}

registry = st.session_state.resource_registry
store = KnowledgeStore(embed_fn=embed_texts)


def _register_and_embed(resource_entry: dict, stored_path, category: str, resource_id: str, extracted_text: str = None):
    registry["resources"].append(resource_entry)
    save_resources(registry)
    text = extracted_text if extracted_text is not None else (extract_text(stored_path) if stored_path else "")
    chunks = chunk_text(text)
    if chunks:
        ids = [f"{resource_id}_{i}" for i in range(len(chunks))]
        metas = [{
            "resource_id": resource_id, "resource_name": resource_entry["name"],
            "category": category, "source_type": resource_entry["source_type"],
            "version": resource_entry["version"], "upload_date": resource_entry["last_updated"],
        } for _ in chunks]
        store.add_documents(ids, chunks, metas)
    return len(chunks)


# ============================================================ STARTER PACK
with st.container(border=True):
    scol1, scol2 = st.columns([3, 1])
    with scol1:
        st.markdown("**📦 Starter Resource Pack**")
        st.caption(
            f"{len(SEED_MANIFEST)} pre-researched, sourced briefs covering Disease, Pricing, Policy, Macro, "
            "Innovation, Competition, and Market Intelligence for the Indian cardiac market — so the AI agents "
            "aren't starting from zero. " + ("Already loaded." if is_seeded() else "Not loaded yet.")
        )
    with scol2:
        if st.button("Load / Reload Starter Pack", type="primary" if not is_seeded() else "secondary"):
            with st.spinner("Loading starter resources into the knowledge base..."):
                result = seed_starter_resources(store=store)
            st.session_state.resource_registry = result["registry"]
            registry = result["registry"]
            if result["added"]:
                st.session_state.activity_log.add(
                    "upload", f"Loaded starter resource pack ({len(result['added'])} new resources)",
                    {"resources": result["added"]},
                )
                st.success(f"Added {len(result['added'])} starter resources. {len(result['skipped'])} already present, skipped.")
            else:
                st.info("All starter resources are already loaded.")
            st.rerun()

tab_add, tab_browse, tab_search = st.tabs(["➕ Add Resource", "📚 Browse & Manage", "🔎 Search Knowledge Base"])

# ============================================================== ADD RESOURCE
with tab_add:
    st.subheader("Add a new resource")
    with st.form("add_resource_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            resource_name = st.text_input("Resource Name*")
            source_type = st.selectbox("Source Type*", SOURCE_TYPES)
            url = st.text_input("URL (if applicable)", help="For Website / Government Website / News Feed / API types, content will be fetched live.")
            refresh_freq = st.selectbox("Refresh Frequency", ["Manual", "Daily", "Weekly", "Monthly", "Quarterly"])
        with col2:
            uploaded_file = st.file_uploader(
                "Local File (if uploaded)",
                type=["pdf", "csv", "xlsx", "xls", "pptx", "docx", "txt", "md"],
            )
            fetch_now = st.checkbox("Fetch URL content now", value=True,
                                     help="Uncheck to just register the URL as a reference without fetching content yet.")
            notes = st.text_area("Notes")

        submitted = st.form_submit_button("Add Resource", type="primary")

    if submitted:
        if not resource_name:
            st.error("Resource Name is required.")
        else:
            category = classify_resource(resource_name, source_type, notes)
            folder = folder_for_category(category)
            resource_id = str(uuid.uuid4())[:8]

            stored_path = None
            fetched_text = None
            fetch_error = None

            if uploaded_file is not None:
                stored_path = store_new_version(
                    folder, resource_name,
                    source_path=None,
                    uploaded_bytes=uploaded_file.getvalue(),
                    uploaded_filename=uploaded_file.name,
                )
            elif url and source_type in LIVE_FETCH_TYPES and fetch_now:
                try:
                    with st.spinner(f"Fetching {url} ..."):
                        fetched_text = fetch_url_text(url)
                    stored_path = store_new_version(
                        folder, resource_name,
                        source_path=None,
                        uploaded_bytes=fetched_text.encode("utf-8"),
                        uploaded_filename=f"{resource_name[:40]}.txt",
                    )
                except FetchError as e:
                    fetch_error = str(e)

            resource_entry = {
                "id": resource_id,
                "name": resource_name,
                "category": category,
                "source_type": source_type,
                "url": url,
                "local_file": str(stored_path) if stored_path else None,
                "refresh_frequency": refresh_freq,
                "status": "Active" if not fetch_error else "Fetch failed — retry from Browse & Manage",
                "last_updated": datetime.now().isoformat(timespec="seconds"),
                "version": 1,
                "notes": notes,
                "enabled": True,
            }

            n_chunks = _register_and_embed(resource_entry, stored_path, category, resource_id, extracted_text=fetched_text)

            st.session_state.activity_log.add(
                "upload", f"Added resource '{resource_name}' → classified as {category}",
                {"resource_id": resource_id, "category": category, "chunks_indexed": n_chunks},
            )

            if fetch_error:
                st.warning(f"Resource added, but the live fetch failed: {fetch_error}. You can retry from Browse & Manage → Refresh.")
            else:
                st.success(f"Added '{resource_name}' and auto-classified as **{category}** → stored in `knowledge/{folder}/` "
                           f"({n_chunks} chunks indexed).")
            st.rerun()

# =============================================================== BROWSE/MANAGE
with tab_browse:
    st.subheader("All resources")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        category_filter = st.multiselect("Filter by category",
                                          sorted(set(r["category"] for r in registry["resources"])) or [])
    with col_f2:
        if st.button("🔄 Refresh All Resources", help="Live re-fetches every resource that has a URL"):
            refreshable = [r for r in registry["resources"] if r.get("url")]
            success_count, fail_count = 0, 0
            progress = st.progress(0.0)
            for i, r in enumerate(refreshable):
                try:
                    text = fetch_url_text(r["url"])
                    folder = folder_for_category(r["category"])
                    stored_path = store_new_version(folder, r["name"], source_path=None,
                                                      uploaded_bytes=text.encode("utf-8"),
                                                      uploaded_filename=f"{r['name'][:40]}_refresh.txt")
                    r["version"] += 1
                    r["last_updated"] = datetime.now().isoformat(timespec="seconds")
                    r["local_file"] = str(stored_path)
                    chunks = chunk_text(text)
                    if chunks:
                        ids = [f"{r['id']}_v{r['version']}_{j}" for j in range(len(chunks))]
                        metas = [{"resource_id": r["id"], "resource_name": r["name"], "category": r["category"],
                                  "source_type": r["source_type"], "version": r["version"],
                                  "upload_date": r["last_updated"]} for _ in chunks]
                        store.add_documents(ids, chunks, metas)
                    success_count += 1
                except FetchError:
                    fail_count += 1
                progress.progress((i + 1) / max(len(refreshable), 1))
            save_resources(registry)
            st.session_state.activity_log.add("refresh", f"Refresh All: {success_count} succeeded, {fail_count} failed", {})
            st.success(f"Refreshed {success_count} resource(s). {fail_count} failed (no valid URL or fetch error).")
            st.rerun()

    resources = registry["resources"]
    if category_filter:
        resources = [r for r in resources if r["category"] in category_filter]

    if not resources:
        st.info("No resources yet. Add one in the 'Add Resource' tab, or load the Starter Pack above.")

    for r in resources:
        with st.expander(f"{'✅' if r.get('enabled', True) else '⬜'} {r['name']}  ·  {r['category']}  ·  v{r['version']}"):
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Source Type:** {r['source_type']}")
            c1.markdown(f"**Status:** {r['status']}")
            c2.markdown(f"**Last Updated:** {r['last_updated']}")
            c2.markdown(f"**Refresh Frequency:** {r['refresh_frequency']}")
            c3.markdown(f"**URL:** {r['url'] or '—'}")
            c3.markdown(f"**Notes:** {r['notes'] or '—'}")

            enabled = st.checkbox("Enable for analysis", value=r.get("enabled", True), key=f"enable_{r['id']}")
            if enabled != r.get("enabled", True):
                r["enabled"] = enabled
                save_resources(registry)

            folder = folder_for_category(r["category"])
            versions = list_versions(folder, r["name"])
            if versions:
                st.markdown(f"**Versions stored:** {', '.join(v.name for v in versions)}")

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                if r.get("url") and st.button("🔄 Refresh this resource (live fetch)", key=f"refresh_{r['id']}"):
                    try:
                        with st.spinner(f"Fetching {r['url']} ..."):
                            text = fetch_url_text(r["url"])
                        stored_path = store_new_version(folder, r["name"], source_path=None,
                                                          uploaded_bytes=text.encode("utf-8"),
                                                          uploaded_filename=f"{r['name'][:40]}_refresh.txt")
                        r["version"] += 1
                        r["last_updated"] = datetime.now().isoformat(timespec="seconds")
                        r["local_file"] = str(stored_path)
                        r["status"] = "Active"
                        chunks = chunk_text(text)
                        if chunks:
                            ids = [f"{r['id']}_v{r['version']}_{j}" for j in range(len(chunks))]
                            metas = [{"resource_id": r["id"], "resource_name": r["name"], "category": r["category"],
                                      "source_type": r["source_type"], "version": r["version"],
                                      "upload_date": r["last_updated"]} for _ in chunks]
                            store.add_documents(ids, chunks, metas)
                        save_resources(registry)
                        st.session_state.activity_log.add("refresh", f"Refreshed resource '{r['name']}' to v{r['version']}", {"resource_id": r["id"]})
                        st.success(f"Updated Successfully — now at v{r['version']}.")
                        st.rerun()
                    except FetchError as e:
                        r["status"] = f"Fetch failed: {e}"
                        save_resources(registry)
                        st.error(f"Refresh failed: {e}")
            with bcol2:
                if st.button("🗑️ Remove", key=f"remove_{r['id']}"):
                    registry["resources"] = [x for x in registry["resources"] if x["id"] != r["id"]]
                    save_resources(registry)
                    st.session_state.activity_log.add("system", f"Removed resource '{r['name']}'", {"resource_id": r["id"]})
                    st.rerun()

    st.divider()
    st.subheader("Export / Import Knowledge Base Configuration")
    ecol1, ecol2 = st.columns(2)
    with ecol1:
        st.download_button(
            "⬇️ Export resources.json",
            data=str(registry),
            file_name="resources_export.json",
            mime="application/json",
        )
    with ecol2:
        import_file = st.file_uploader("Import resources.json", type=["json"], key="import_resources")
        if import_file is not None and st.button("Import"):
            import json
            imported = json.loads(import_file.getvalue())
            save_resources(imported)
            st.session_state.resource_registry = imported
            st.success("Knowledge base configuration imported.")
            st.rerun()

# =================================================================== SEARCH
with tab_search:
    st.subheader("Search across all uploaded resources")
    query = st.text_input("Search query")
    if query:
        results = store.query(query, n_results=8)
        if not results:
            st.info("No matches found (or no documents indexed yet).")
        for r in results:
            meta = r.get("metadata", {})
            st.markdown(f"**{meta.get('resource_name', 'Unknown')}** · {meta.get('category', '—')}")
            st.caption(r["text"][:400] + ("..." if len(r["text"]) > 400 else ""))
            st.divider()
    st.caption(f"Vector store backend: `{store.backend}` · {store.count()} chunks indexed.")
