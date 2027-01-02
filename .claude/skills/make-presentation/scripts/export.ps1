# pptx を PDF と，1枚ずつの PNG に書き出す．Windows の PowerPoint と PowerShell 7 で走らせる：
#   ./export.ps1 資料.pptx 出力フォルダ [横の画素数]
# 読み取り専用・窓なしで開き，自分が開いた写しだけを閉じる．PowerPoint を使う処理と同時に走らせない．
param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string]$Out, [int]$Width = 1600)
$ErrorActionPreference = 'Stop'
$Path = (Resolve-Path -LiteralPath $Path).Path
$Out = (New-Item -ItemType Directory -Force -Path $Out).FullName
$app = New-Object -ComObject PowerPoint.Application      # ユーザーが開いている PowerPoint と同じ実体につながる
$deck = $app.Presentations.Open($Path, -1, 0, 0)         # 読み取り専用・窓なし
try {
    $height = [int]($Width * $deck.PageSetup.SlideHeight / $deck.PageSetup.SlideWidth)
    foreach ($slide in $deck.Slides) { $slide.Export((Join-Path $Out ('{0:00}.png' -f $slide.SlideIndex)), 'PNG', $Width, $height) }
    $deck.SaveCopyAs((Join-Path $Out ([IO.Path]::GetFileNameWithoutExtension($Path) + '.pdf')), 32)
    "書き出した：PNG $($deck.Slides.Count) 枚と PDF（$Out）"
} finally {
    $deck.Close()                                        # 自分が開いた分だけを閉じる．$app.Quit() は呼ばない
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($deck)
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}
