# 블로그 운영 체크리스트

## Windows에서 Hugo 최초 설치

이 저장소의 배포 환경과 같은 Extended 버전을 설치합니다.

```powershell
winget install --id Hugo.Hugo.Extended --exact --version 0.154.2
```

설치 직후에는 PowerShell 또는 VS Code 터미널을 완전히 닫았다가 다시 열고 확인합니다.

```powershell
hugo version
```

## 작업을 시작할 때

```powershell
git status --short
git pull --ff-only
```

`git status`에서 내가 수정하지 않은 파일이 보이면 먼저 확인합니다. `--ff-only`는 원격 이력을 실수로 합치는 일을 막아 줍니다.

## 새 글 만들기

글의 성격에 맞는 기존 폴더를 사용합니다. 화면에서는 모두 **Writing**에 함께 표시됩니다.

```powershell
hugo new notes/topic-name/index.md
hugo new papers/topic-name/index.md
hugo new code/topic-name/index.md
```

초안은 front matter의 `draft: true`로 두고 작성합니다.

## 로컬에서 확인

```powershell
hugo server -D
```

브라우저에서 `http://localhost:1313/hyul-blog/`를 열어 모바일 폭과 다크 모드를 함께 확인합니다. 배포 전에는 초안 제외 빌드도 검사합니다.

```powershell
hugo --gc --minify
```

## 저장하기 전 안전 확인

```powershell
git diff --check
git diff --stat
git diff
```

순서대로 공백 오류, 변경 파일 개수, 실제 변경 내용을 확인합니다. 이상이 없을 때만 저장합니다.

```powershell
git add -p
git diff --cached
git commit -m "content: add topic note"
git push
```

`git add -p`는 변경을 하나씩 확인하며 추가하므로 엉뚱한 파일이 함께 올라가는 것을 막아 줍니다. `git diff --cached`는 커밋에 실제로 들어갈 최종 내용입니다.

## 일별 방문 통계 켜기

1. GoatCounter에서 사이트를 만들고 site code를 정합니다.
2. `hugo.toml`의 `goatcounterCode = ""`에 site code를 넣습니다.
3. 배포 후 GoatCounter 대시보드에서 오늘 방문, 페이지뷰, 유입 경로와 인기 글을 확인합니다.
4. 본인 방문을 통계에서 빼려면 GoatCounter 설정의 **Ignore visits**를 사용합니다.
