"""
Streamlit + OpenAI 챗봇. Streamlit Community Cloud 배포 시 Secrets에 OPENAI_API_KEY 설정.
"""

from __future__ import annotations

import streamlit as st
from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"
OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "gpt-4.1",
]


def get_api_key() -> str:
    key = (st.secrets.get("OPENAI_API_KEY") or "").strip()
    if not key:
        st.error(
            "**API 키가 없습니다.**\n\n"
            "- **로컬:** `.streamlit/secrets.toml.example` 참고해 `secrets.toml` 생성\n"
            "- **Cloud:** 앱 **Settings → Secrets**에 `OPENAI_API_KEY` 추가"
        )
        st.stop()
    return key


def load_client() -> OpenAI:
    return OpenAI(api_key=get_api_key())


def default_model_name() -> str:
    m = st.secrets.get("OPENAI_MODEL")
    if isinstance(m, str) and m.strip():
        return m.strip()
    return DEFAULT_MODEL


def main() -> None:
    st.set_page_config(
        page_title="OpenAI 챗봇",
        page_icon="💬",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    st.title("OpenAI 챗봇")
    st.caption("Streamlit Community Cloud에서 Secrets로 API 키를 설정하세요.")

    with st.sidebar:
        st.header("설정")
        model_options = list(dict.fromkeys([default_model_name()] + OPENAI_MODELS))
        model = st.selectbox("모델", model_options, index=0)
        temperature = st.slider("temperature", 0.0, 1.5, 0.7, 0.05)

        system_prompt = st.text_area(
            "시스템 프롬프트 (선택)",
            value="You are a helpful assistant. Answer clearly and concisely. "
            "If the user writes in Korean, reply in Korean unless they ask otherwise.",
            height=120,
        )
        if st.button("대화 초기화", type="secondary"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    client = load_client()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("메시지를 입력하세요…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        api_messages = [{"role": "system", "content": system_prompt.strip()}]
        api_messages.extend(st.session_state.messages)

        def token_stream():
            stream = client.chat.completions.create(
                model=model,
                messages=api_messages,
                temperature=temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

        with st.chat_message("assistant"):
            full = st.write_stream(token_stream())

        st.session_state.messages.append({"role": "assistant", "content": full})


if __name__ == "__main__":
    main()
