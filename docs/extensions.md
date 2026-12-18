# 开发向量扩展

扩展替换的是向量存储与检索，不替换 ORM、文本分块、权限或嵌入模型。当前协议只支持能参与同一个 SQL 事务的实现；独立远程向量服务没有跨库原子提交保证，不在本协议范围内。

## 加载

安装插件的 `embedding` 可选依赖和扩展所需的数据库驱动。模块必须可从机器人进程导入。配置来自可信的部署环境，不能由聊天用户传入。

```dotenv
KNOWLEDGE_VECTOR_EXTENSION=my_package.store:Store
KNOWLEDGE_VECTOR_ENCODING=float32
```

`Store` 可以是无参类或返回实例的同步工厂。省略 `:Store` 时，模块必须声明 `__extension__ = Store`。`@sqlite` 和 `@postgres` 分别指向内置扩展模块。只选择一个扩展；解析失败、方言错误、编码不受支持或已存版本归属不同都会阻止启动，不自动回退。

完整接口见 [vector.py](../src/knowledge/vector.py)。无需继承 `VectorStore`，直接实现其结构。可参考 [SQLite](../src/knowledge/builtins/extensions/sqlite/store.py) 与 [PostgreSQL](../src/knowledge/builtins/extensions/postgres.py)。例如已有实现可在模块中提供有类型检查的工厂：

```python
from knowledge.vector import VectorStore

from .provider import Store


def __extension__() -> VectorStore:
    return Store()
```

## 数据与生命周期

- `name` 是稳定的持久化名称，1 至 128 个字符；不要占用 `sqlite`、`postgres`。`encodings` 是非空 `frozenset[str]`，每项 1 至 64 个字符。初始化时可按实际数据库能力缩小范围。
- 所有方法均为异步，首个业务参数为 `AsyncConnection`。只使用本次提供的连接，不保存、不关闭、不提交或回滚。不要让外部副作用逃出事务。构造函数不连接数据库，不调用尚在初始化的父插件。
- `initialize(connection)` 在启动时完成方言检查及连接设置。`check_health(connection)` 返回 `(可用性, 诊断信息)`，会在启动和健康检查时调用。扩展自行负责物理表和迁移；自管表不要交给 ORM 自动生成删除操作。
- `create_index(connection, index)` 准备版本，重试时可能再次调用，不能清掉已完成的索引项。`drop_index(connection, index)` 只清理该版本。`VectorIndex` 含 `id`、`kb_id`、`dimension`、`encoding`；读写始终使用传入版本的编码，不读当前配置推断旧格式。
- `write(connection, index, rows)` 写入 `VectorRow(entry_id, doc_id, vector)`。向量已经归一化；压缩属于扩展内部行为。`delete(connection, index, entry_ids)` 只移除指定项。主键是 **entry_id**，不是文档 ID 或原文块 ID。
- `search(connection, index, vector, *, limit, doc_ids=None)` 返回 `list[ScoredEntry]`。限定库和版本，`None` 表示不过滤，空序列表示无匹配。先按文档 ID 过滤，再取前 `limit` 个唯一索引项。返回有限的余弦相似度而非距离，分数越大越相似。不要在扩展内部另开读事务。

SQLite 的 `int8` 按向量最大绝对值缩放至 127 后取整，查询向量也使用相同规则。PostgreSQL 的 `float16` 使用独立 `halfvec` 表。两者均为有损编码，比较召回率时应使用自己的真实语料。切换编码时新旧版本需要短暂共存，请预留空间。

## 验收

使用独立临时数据库验证首次写入、替换、删除、文档预过滤、跨库隔离、写入失败回滚、重建取消和重试。对照 `tests/test_extensions.py` 检查错误分数、越界结果和编码切换。通过 `KNOWLEDGE_TEST_DATABASE_URL` 指定专用 PostgreSQL 测试库，`KNOWLEDGE_TEST_ENCODING` 选择编码；不要指向业务库。
