# 知识库插件架构

插件接收调用方准备好的有序文本块，交付可定位到原文的检索结果。文档解析、切块、权限、命令和聊天回复属于调用方。

## 包结构

```text
nonebot-plugin-knowledge/
├── pyproject.toml
├── README.md
├── LICENSE
├── .github/workflows/
│   ├── ci.yml
│   └── release.yml
├── docs/design.md
├── src/knowledge/
│   ├── __init__.py          # NoneBot 插件入口、生命周期、公开函数导出
│   ├── config.py            # 推理设备和批次大小
│   ├── types.py             # ChunkInput、KnowledgeBaseInfo、DocumentInfo、ChunkHit 等公开类型
│   ├── errors.py            # 调用方可捕获的领域错误
│   ├── embedder.py          # 固定 BGE 模型的本地加载、查询和文本块编码
│   ├── bases.py             # 创建、列举、修改、归档、恢复和永久删除知识库
│   ├── documents.py         # 文档和有序文本块的写入事务
│   ├── document_reads.py    # 文档、文本块和相邻块查询
│   ├── search.py            # 选取索引、编码查询、向量召回、跨库排名和命中装配
│   ├── backups.py           # 结构化备份格式、导出和事务恢复
│   ├── health.py            # 汇总存储和本地模型的探测结果
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── versions.py      # 索引模型指纹校验、创建版本、激活并回收被取代版本
│   │   ├── writer.py        # 为指定版本批量写入、移除块对应的索引项和向量
│   │   ├── job_records.py   # 查询和转换重建作业记录
│   │   ├── reindex.py       # 调度、取消、重试和启动恢复
│   │   └── rebuild.py       # 批量重建、检查点和索引切换
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── tables.py        # 关系表映射、外键、唯一约束
│   │   ├── database.py      # 会话绑定、读快照、库级写锁和后端选择
│   │   ├── sqlite_hooks.py  # 扩展加载、连接参数和迁移过滤
│   │   ├── vector_store.py  # 向量后端抽象接口
│   │   └── vectors/
│   │       ├── __init__.py
│   │       ├── sqlite.py    # sqlite-vec 表与向量查询
│   │       └── postgres.py  # pgvector 和 PostgreSQL 查询
│   ├── migrations/          # 按发布顺序保留数据库迁移
│   └── py.typed
└── tests/
    ├── conftest.py
    ├── test_bases.py
    ├── test_documents.py
    ├── test_search.py
    ├── test_reindex.py
    ├── test_backups.py
    ├── test_invariants.py
    ├── test_hygiene.py
    ├── test_migrations.py
    └── test_sqlite_lifecycle.py
```

## 依赖和所有权

- 顶层业务模块定义公开操作。入口直接导出这些操作，在 NoneBot 启动和关闭时管理共享编码器和重建任务。ORM 的会话工厂接入点放在 database.py。应用层对外返回公开数据类型，ORM 实例留在事务内部。
- documents 拥有原文、块顺序和来源标识。indexing 拥有索引项、版本和重建进度。embedder 输入字符串，输出向量。向量后端输入索引项 ID 和向量，返回索引项 ID 与分数。search 将索引项关联到原始块后，才向调用方返回 chunk_id。
- search、documents 和 reindex 可以使用 indexing 和 storage。indexing 可以使用 storage。存储后端只依赖数据库组件与向量接口。具体数据库仅由 database 选择。通用 SQL 查询就近放在使用它的业务模块。
- 跨模块写入由发起操作管理事务。内部函数显式接收 session。backups 恢复时复用 documents 的事务内写入函数，索引写入与文档变更一同提交。多次提交的重建由 rebuild 管理检查点。

## 关键路径

1. 写入文档。add_document 取得库级写锁，按来源新增或替换文档及有序块。编码在事务和库锁之外完成，writer 只把已有向量写入索引项和向量表。任一步失败则回滚，原文与索引保持一致。写入前校验库标识、标题和来源标识的长度，避免超出列宽。
2. 检索。search 选择目标库的活跃版本，将元数据过滤应用到候选范围，只编码一次查询。在各版本取近邻后回查原始块和文档。索引选择、召回和回查使用同一次数据库读快照。候选跨库按余弦分数排名，同分按索引项 ID 排序后取 Top K。没有活跃索引的库记入 skipped_kbs。
3. 重建。rebuild_kb 创建新版本，从已有块生成向量并保存进度。最终在库级锁内核对文档修订，检测到变动时按块 ID 补齐目标版本缺少的向量，并在同一事务内切换活跃版本。切换时回收被取代版本的向量存储、索引项和版本行。取消或失败保留原活跃版本。重建保留块 ID，可恢复的作业从检查点继续，目标版本已被取代的作业不能重试。
4. 固定模型。所有索引都由 BAAI/bge-small-zh-v1.5 构建，维度 512，权重修订固定，推理使用本地缓存。IndexMeta 的单行记录模型名、修订和维度，读写索引前校验；指纹不符时要求迁移数据库并重建全部知识库。
5. 备份。保存库说明、文档元数据和有序块。恢复时在目标数据库用固定模型重建向量。备份格式版本与索引版本分别管理。

## 存储

- 关系表：nonebot_plugin_knowledge_kb、_doc、_index、_index_meta、_chunk、_index_entry、_job。
- SQLite：每个索引版本一张 sqlite-vec 虚拟表 nonebot_plugin_knowledge_vec_v{id}。sqlite-vec 扩展按引擎挂到新连接上，并设置 WAL、foreign_keys 和 busy_timeout。
- PostgreSQL：向量存放在迁移创建的 nonebot_plugin_knowledge_chunk_vec，每个索引版本一个 HNSW 部分索引 idx_kb_vec_hnsw_v{id}。
- Alembic 过滤器在模块导入期注册，把插件管理的虚拟表和影子表排除出 autogenerate 反射，早于 nonebot_plugin_orm 的启动钩子。
- 迁移 7f3a91c04d18 删除旧的模型列，清空全部向量、索引项和版本，改名索引相关表，并写入 IndexMeta 行。

## 验收

同一套测试可在 SQLite 和 PostgreSQL 上验证公开 API，覆盖索引隔离、过滤后取 Top K、文档删除、替换失败回滚、重建并发写入和索引切换期间的检索，以及旧库迁移和备份恢复。发布包另做 NoneBot 启动和关闭检查，使用固定模型离线写入并检索。
