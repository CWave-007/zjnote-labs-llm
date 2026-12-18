"""模型接入层（provider / 路由 / 长缓存 / 预算）（labs_llm）。

多源 OpenAI 兼容接入：provider 注册、按任务路由、长期响应缓存、 逐次计费与预算闸门、prompt 模板。只用标准库（urllib），不绑定 SDK。

由 opensource/build_repos.py 从主仓生成，请勿手改；改主仓或 repos.yml 后重跑。
"""
__version__ = "1.54.0"
