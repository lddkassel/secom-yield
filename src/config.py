# 复现 arXiv:2406.04533
# 来源：[论文] 论文给出 / [假设] 论文没写 / [新增] 论文没有

SEED = 42                # 随机种子，保证结果可复现 [假设]
SEEDS = list(range(10))  # 多种子重复时用的种子 0–9 [新增]
TEST_SIZE = 0.3          # 测试集比例 30% [论文]
SPLIT_METHOD = "time"    # train/test 划分方式：time = 按时间前 70%/后 30%；stratified = 随机分层 [假设]

MISSING_THRESHOLD = 0.5  # 缺失超过 50% 的列删除 [论文]
PREPROCESS_MODE = "before_split"  # 预处理在哪里 fit [假设]：
#   "before_split"      全部数据：删缺失列 → 插补 → 删常数列 → 相关性过滤；split 后只在 train 上 fit 缩放
#   "drop_before_split" 全部数据：删缺失列和常数列；split 后在 train 上：删列 → 缩放 → 插补 → 相关性过滤
#   "fold"              全部预处理都在 split 后只用 train fit：删列 → 缩放 → 插补 → 相关性过滤
CORR_THRESHOLD = 0.7     # 相关系数超过 0.7 的特征删一个 [论文]
CORR_METHOD = "kept"     # 删哪一个：kept = 只和前面保留的列比；any = 和前面任一列比 [假设]
IMPUTE_METHOD = "knn"    # 插补方法：knn / mean / median / most_frequent / mice [假设]
KNN_K = 5                # k-NN 插补的邻居数 [假设]
MICE_MAX_ITER = 10          # MICE 最大迭代轮数 [假设]
MICE_N_NEAREST = 30         # MICE 每列只用最相关的 30 列回归，用来提速 [新增]

K_TOP = 90               # 排序类方法每种选前 90 个特征 [假设]
K_SFS = 15               # SFS 选的特征数 [假设]
MIN_VOTES = 3            # 至少 3 票才保留 [论文]
USE_SFS = False          # 是否运行 SFS，开发时先关 [新增]

BORUTA_MAX_DEPTH = 5         # Boruta 里随机森林的最大深度 [假设]
BORUTA_INCLUDE_WEAK = True   # Boruta 同时算上 tentative（support_weak_）特征 [假设]
RFE_STEP = 0.1               # RFE 每轮删掉 10% 的特征 [假设]
RFE_RF_N_ESTIMATORS = 200    # RFE 用的随机森林树数 [假设]
LR_MAX_ITER = 5000           # RFE 里 LogisticRegression 的最大迭代次数 [假设]
SVC_MAX_ITER = 10000         # RFE 里 LinearSVC 的最大迭代次数 [假设]
LASSO_C = 0.1                # L1 逻辑回归的正则化强度倒数 [假设]
SFS_XGB_N_ESTIMATORS = 100   # SFS 里 XGBoost 的树数 [假设]
SFS_XGB_MAX_DEPTH = 3        # SFS 里 XGBoost 的最大深度 [假设]
SFS_CV = 3                   # SFS 内部交叉验证折数 [假设]
SFS_SCORING = "balanced_accuracy"  # SFS 的评分指标 [假设]

RESULTS_DIR = "reports"       # 结果文件保存目录，相对项目根目录 [新增]
USE_CACHE = True             # VotingSelector 的 fit 结果缓存到磁盘 [新增]
CACHE_DIR = "cache"          # 缓存目录，相对项目根目录 [新增]

SMOTE_RATIO_II = 0.7         # 场景 II：SMOTE 后 fail/pass = 0.7 [假设]
SMOTE_RATIO_III = 0.4        # 场景 III：先 SMOTE 到 fail/pass = 0.4 [假设]
UNDER_RATIO_III = 0.8        # 场景 III：再欠采样 pass 到 fail/pass = 0.8 [假设]

MODEL_LR_MAX_ITER = 5000     # 分类模型 LogisticRegression 的最大迭代次数 [假设]

CV_SPLITS = 5            # 交叉验证折数 [论文]
CV_REPEATS = 3           # 交叉验证重复次数 [新增]
