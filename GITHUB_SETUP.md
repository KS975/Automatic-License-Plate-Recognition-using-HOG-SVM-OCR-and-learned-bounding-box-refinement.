# Publish the project Git history to GitHub

## Apply the professor-feedback update to an existing V3 repository

If you already published the V3 box-refinement project, extract the feedback delta ZIP over that repository's root, keeping the relative paths intact. The update is based on `d073f771d841b9239b65eccbe504116f2628c6b3` and contains only new or changed files. No Git bundle restore is necessary. Review `git status`, commit the changed files and push to the existing authorized branch. Check the instructor can access the updated branch (or merge the update into the default branch with the team's agreement). The latest README and the revised paper include the data source and project code links.

The distribution ZIP includes the project source and a `ALPR_Research_History.bundle` file. The bundle contains genuine local Git commits from the preserved proposal baseline through the expanded experiments. A local bundle is not a hosted GitHub repository; a team member needs to push the history to GitHub to satisfy the instructor's requested code link.

## If the team does not yet have a repository

1. Sign in to your GitHub account. Create a new empty repository (for example `ECEGR4750-ALPR`) using the web interface. Choose the visibility with your team and ensure the instructor can access it. Do not initialize the repository with a README or license, because those already exist in the history where applicable.
2. Unzip this distribution and open a terminal in the directory containing `ALPR_Research_History.bundle`. Run:

```bash
git clone ALPR_Research_History.bundle ALPR_Research
git -C ALPR_Research remote remove origin
git -C ALPR_Research remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git -C ALPR_Research push -u origin main
```

Replace `YOUR_USERNAME/YOUR_REPO` with the actual empty repository address. Sign in to GitHub when requested. The clone restores all prior commits and the final experiment files.

## If the team already has a repository

Clone the bundle as above and add the team's repository as a second remote. With team authorization, push the experimental history as a separate branch and have the team review/merge it. Do not force-push or overwrite shared commits.

```bash
git -C ALPR_Research remote add team https://github.com/YOUR_TEAM/YOUR_REPO.git
git -C ALPR_Research push team main:research-revision
```

If the team prefers its existing repository history, copy the code/results into a new branch based on that repository and commit the changes normally. Preserve the local bundle as the historical record.

## Before submission

- Confirm the GitHub repository and intended branch are accessible to the instructor.
- Check that `README_RESEARCH.md`, `results/experiments/progress_log.md`, `summary.csv`, figures, and code are visible.
- Copy the actual repository URL into the paper under Code availability.
- Add the confirmed contribution of each member. Keep subsequent revisions in new commits so the history shows the team's progress.

The raw benchmark images, virtual environment, and local dependency files are intentionally ignored by Git. The dataset downloader and original benchmark license/attribution are included.
