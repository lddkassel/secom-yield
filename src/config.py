# 复现 arXiv:2406.04533
# 来源：[论文] 论文给出 / [假设] 论文没写 / [新增] 论文没有

SEED = 42                # 随机种子，保证结果可复现 [假设]
TEST_SIZE = 0.3          # 测试集比例 30% [论文]

MISSING_THRESHOLD = 0.5  # 缺失超过 50% 的列删除 [论文]
CORR_THRESHOLD = 0.7     # 相关系数超过 0.7 的特征删一个 [论文]
KNN_K = 5                # k-NN 插补的邻居数 [假设]
MICE_MAX_ITER = 10          # MICE 最大迭代轮数 [假设]
MICE_N_NEAREST = 30         # MICE 每列只用最相关的 30 列回归，用来提速 [新增]

K_TOP = 40               # 排序类方法每种选前 40 个特征 [假设]
K_SFS = 15               # SFS 选的特征数 [假设]
MIN_VOTES = 3            # 至少 3 票才保留 [论文]
USE_SFS = False          # 是否运行 SFS，开发时先关 [新增]

CV_SPLITS = 5            # 交叉验证折数 [论文]
CV_REPEATS = 3           # 交叉验证重复次数 [新增]
