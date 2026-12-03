param(
    [Parameter(Mandatory=$true)][string]$CommitMsg,
    [Parameter(Mandatory=$true)][string]$Title,
    [Parameter(Mandatory=$true)][string]$Body,
    [Parameter(Mandatory=$true)][string]$Review
)

$ErrorActionPreference = "Stop"

git commit -m $CommitMsg
git push origin eval
$prOut = gh pr create --base main --head eval --title $Title --body $Body
Write-Output "PR_URL=$prOut"
$prNum = ($prOut -split '/')[-1].Trim()
gh pr review $prNum --comment -b $Review
gh pr merge $prNum --merge
git fetch origin main
git checkout main
git pull --ff-only origin main
git checkout eval
git merge main --no-edit
git push origin eval
