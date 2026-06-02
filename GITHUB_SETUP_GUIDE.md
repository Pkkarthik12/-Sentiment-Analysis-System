# GitHub Upload Guide

## Step-by-Step Instructions to Upload to GitHub

### 1. Create a GitHub Repository

1. Go to [github.com](https://github.com)
2. Click the **+** icon in the top right → **New repository**
3. Enter repository name: `sentiment-analysis-ml`
4. Add description: "Production-ready ML project for sentiment classification"
5. Choose visibility:
   - **Public** - Everyone can see your code
   - **Private** - Only you can access
6. **DO NOT** initialize with README, .gitignore, or license (we have them)
7. Click **Create repository**

### 2. Setup Git Locally

#### Option A: If you haven't initialized git yet

```bash
cd sentiment_analysis_ml

# Initialize git
git init

# Set up git config (one-time)
git config user.name "Your Name"
git config user.email "your.email@github.com"

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: Production-ready sentiment analysis ML project"

# Add remote repository
git remote add origin https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git

# Push to GitHub
git branch -M main
git push -u origin main
```

#### Option B: If you already have a git repository

```bash
cd sentiment_analysis_ml

git remote add origin https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git
git branch -M main
git push -u origin main
```

### 3. Using SSH Instead of HTTPS (Recommended)

Set up SSH key for passwordless pushes:

```bash
# Generate SSH key (if you don't have one)
ssh-keygen -t ed25519 -C "your.email@github.com"

# Add to SSH agent
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519

# Go to GitHub Settings → SSH and GPG keys → New SSH key
# Paste the content of ~/.ssh/id_ed25519.pub

# Use SSH URL instead:
git remote set-url origin git@github.com:YOUR_USERNAME/sentiment-analysis-ml.git
```

### 4. Verify Upload

```bash
# Check remote
git remote -v

# Check branch
git branch -a

# View commits
git log --oneline -5
```

You should see output like:
```
origin  https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git (fetch)
origin  https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git (push)
```

## 5. Add Important Files (After Upload)

### 5.1 Create GitHub-Specific Files

#### Create `.github/workflows/tests.yml` (CI/CD)

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov
    - name: Run tests
      run: pytest tests/ --cov=src
```

#### Create `README_GITHUB.md` additions

After pushing, edit README on GitHub to add:

```markdown
## Installation

```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git
cd sentiment-analysis-ml
pip install -r requirements.txt
```

## GitHub Status

![Tests](https://github.com/YOUR_USERNAME/sentiment-analysis-ml/workflows/Tests/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
```

## 6. Common Git Commands

```bash
# View changes
git status

# See what changed
git diff

# Stage specific files
git add src/model.py

# Commit changes
git commit -m "Add new feature: ensemble models"

# Push to GitHub
git push origin main

# Pull latest changes
git pull origin main

# Create a new branch for features
git checkout -b feature/new-feature
git push -u origin feature/new-feature
```

## 7. .gitignore Explanation

The `.gitignore` file already excludes:
- `__pycache__/` - Python cache files
- `*.pyc` - Compiled Python files
- `venv/` - Virtual environment
- `models/*.pkl` - Large model files
- `logs/*.log` - Log files
- `.DS_Store` - macOS files
- `.idea/` - IDE configuration

**Large model files** won't be tracked by default. If you want to share models:
- Use [Git LFS](https://git-lfs.github.com/) (Large File Storage)
- Or create a separate releases section on GitHub
- Or document how to download pre-trained models

## 8. Best Practices

### Branch Management
```bash
# Main branch for releases
git checkout main

# Development branch
git checkout -b develop

# Feature branches
git checkout -b feature/description
```

### Commit Messages
```bash
# Good commit messages
git commit -m "Add sentiment ensemble predictor"
git commit -m "Fix data loader NaN handling"
git commit -m "Update documentation with examples"

# Avoid vague messages
# ❌ git commit -m "fix stuff"
# ❌ git commit -m "updates"
```

### Pull Requests
1. Push to feature branch
2. Go to GitHub and click "Compare & pull request"
3. Add detailed description
4. Request reviews
5. Address feedback
6. Merge when approved

## 9. Troubleshooting

### Problem: "remote origin already exists"
```bash
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git
```

### Problem: "permission denied (publickey)"
- Check SSH key setup
- Or use HTTPS with token authentication

### Problem: "failed to push some refs"
```bash
# Pull latest changes first
git pull origin main
# Fix any conflicts
git push origin main
```

### Problem: Files not showing on GitHub
```bash
# Check .gitignore isn't hiding them
git check-ignore -v src/my_file.py

# Force add if needed
git add -f src/my_file.py
```

## 10. After Upload

### Update About Section
1. Go to repository settings
2. Add description: "Production-ready ML project for sentiment classification using NLP"
3. Add topics: `machine-learning`, `nlp`, `sentiment-analysis`, `python`
4. Add website link (if you have one)

### Create Initial Release
```bash
# Create tag
git tag -a v1.0.0 -m "Initial release"
git push origin v1.0.0

# Or create on GitHub:
# Go to Releases → Create a new release
```

### Enable Discussions (Optional)
1. Go to Settings → Features
2. Enable "Discussions"
3. Community can ask questions!

## 11. Next Steps

1. ✅ Upload to GitHub
2. Write a blog post about your ML project
3. Add badges to README (tests, coverage, license)
4. Set up GitHub Pages for documentation
5. Add contributing guidelines
6. Create issue templates
7. Set up automated testing (GitHub Actions)

## Example Complete Commands

```bash
cd sentiment_analysis_ml

# One-time setup
git init
git config user.name "Your Name"
git config user.email "your.email@github.com"

# Add all files
git add .

# First commit
git commit -m "Initial commit: Production-ready sentiment analysis ML project

- Implemented TextPreprocessor with standard and advanced pipelines
- Created FeatureExtractor with TF-IDF vectorization
- Built SentimentModel with multiple algorithms (LR, RF, SVM)
- Added comprehensive evaluation metrics
- Included training and prediction scripts
- Complete documentation and examples
- Unit tests for core components"

# Add remote
git remote add origin https://github.com/YOUR_USERNAME/sentiment-analysis-ml.git

# Push
git branch -M main
git push -u origin main
```

## Resources

- [GitHub Guides](https://guides.github.com/)
- [Git Cheat Sheet](https://education.github.com/git-cheat-sheet-education.pdf)
- [GitHub CLI](https://cli.github.com/)
- [GitHub Actions Documentation](https://docs.github.com/en/actions)

---

**You're all set to share your ML project with the world! 🚀**
