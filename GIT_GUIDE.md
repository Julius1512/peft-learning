# Git 上传流程

> 把本地项目推送到 GitHub，之后在 AutoDL 上一行 `git clone` 拉取

---

## 首次推送（本地 → GitHub）

### 1. 初始化（只需一次）

```bash
cd "c:/1111-new start/project1"
git init
git add -A
git commit -m "feat: PEFT 学习项目初始化"
```

### 2. 创建 GitHub 仓库

1. 打开 <https://github.com/new>
2. Repository name 填 `![1780972203861](image/GIT_GUIDE/1780972203861.png)`
3. ⚠️ **不要勾选** "Add a README" 和 "Add .gitignore"（项目里已有）
4. 点击 **Create repository**

### 3. 关联并推送

```bash
# 把下面 URL 中的 "你的用户名" 换成你的 GitHub 用户名
git remote add origin https://github.com/Julius1512/peft-learning.git
git branch -M main
git push -u origin main
```

推送成功后，访问 `https://github.com/你的用户名/peft-learning` 就能看到代码了。

---

## 后续更新（改代码后同步）

```bash
cd "c:/1111-new start/project1"
git add -A
git commit -m "描述你改了什么"
git push
```
cd "c:/1111-new start/project1"
git add -A
git commit -m "add phase5"
git push
---

## AutoDL 上拉取

每次租好实例，一行命令：

```bash
cd /root/autodl-tmp
git clone https://github.com/你的用户名/peft-learning.git
cd peft-learning
pip install -U transformers accelerate peft datasets bitsandbytes trl gradio tensorboard
export HF_ENDPOINT=https://hf-mirror.com
python verify_env.py
```

如果之前已经 clone 过，更新代码：

```bash
cd /root/autodl-tmp/peft-learning
git pull
```

---

## 国内加速

GitHub 慢的话可以换 Gitee（码云），流程一模一样：

1. [gitee.com](https://gitee.com) 创建仓库
2. `git remote add origin https://gitee.com/你的用户名/peft-learning.git`
3. AutoDL 上 `git clone` 速度飞快



#之后一行命令就可以

cd /root/autodl-tmp
git clone https://github.com/Julius1512/peft-learning.git
