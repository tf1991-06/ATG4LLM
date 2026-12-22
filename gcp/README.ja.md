# GitHub Actions から Qwen3.5 の逐次学習を実行する

ATG4LLM の追加検証用です。0.8B、2B、4B、9B で各45経路、合計180経路を実行します。VMを手動で作る作業や、モデルや実験用ZIPのアップロードは不要です。論文の既存実験はそのまま残しています。

**初回は、GCP管理者による設定と、GitHub所有者による変数2個の登録が必要です。** チャットから起動する場合は変数をもう1個登録します。実行中はブラウザを閉じても構いません。通常のpushではクラウド認証を使わないテストだけが動きます。

[ワークフロー](https://github.com/tf1991-06/ATG4LLM/actions/workflows/atg-gcp.yml) · [GitHubの変数設定](https://github.com/tf1991-06/ATG4LLM/settings/variables/actions) · [GCP初期設定コード](setup.sh) · [実験計画](worker/PLAN.md)

## 1. 専用プロジェクトを用意する

1. GCPの[プロジェクト作成画面](https://console.cloud.google.com/projectcreate)で、新しい専用プロジェクトを作ります。以降で使うのはプロジェクト名の下に表示される **プロジェクトID** です。例は `atg-experiment-12345` です。表示名や数字のプロジェクト番号とは区別します。
2. [お支払い](https://console.cloud.google.com/billing)で有効な請求先アカウントをリンクします。GPUの利用には有料アカウントと割り当て枠が必要です。請求先を決められない場合は管理者に依頼してください。
3. [VPCネットワーク](https://console.cloud.google.com/networking/networks/list)に `default` があり、`us-central1` に同名のサブネットがあることを確認します。実験用VMは一時的な外部IPv4を使い、PyPI、Hugging Face、公開コーパスの配布元、Cloud StorageへHTTPS接続します。SSH接続は使いません。セットアップはVPCやファイアウォールを変更しません。
4. [割り当てとシステム上限](https://console.cloud.google.com/iam-admin/quotas)でサービスを Compute Engine API に絞ります。APIがまだ有効でなければ次節を先に実行します。次の空き枠が必要です。

| 対象 | 1枚で直列 | 2枚で並列 |
|---|---:|---:|
| us-central1 の NVIDIA A100 80GB GPUs（`NVIDIA_A100_80GB_GPUS`） | 1 | 2 |
| GPUs (all regions)（適用される場合） | 1 | 2 |

割り当てが0の場合は該当行から上限の引き上げを申請します。通常のA100 40GBやSpot用の枠は使いません。割り当てがあってもゾーンの実在庫は保証されません。既定のゾーンはアイオワの `us-central1-a` です。選択肢に `us-central1-c` もあります。

**本番や顧客案件と共用しないでください。** 起動役には専用プロジェクト内のVMを作成・削除し、起動スクリプトを設定する権限があります。既存VMがある場合はセットアップと起動前確認の両方で停止します。既存リソースを削除して空にする必要はありません。

## 2. GCP側の初回設定を実行する

プロジェクトのIAMポリシー、カスタムロール、サービスアカウント、Workload Identity プール、API有効化とバケットを管理できるアカウントで [Cloud Shell](https://shell.cloud.google.com/) を開きます。下の1行目の値だけを専用プロジェクトのIDに変更し、まとめて実行します。権限確認画面では対象アカウントとプロジェクトを確認してください。

```bash
PROJECT_ID='ここをプロジェクトIDに変更'
ATG_DIR="$(mktemp -d)"
git clone --depth 1 --branch main https://github.com/tf1991-06/ATG4LLM.git "$ATG_DIR/ATG4LLM" &&
  bash "$ATG_DIR/ATG4LLM/gcp/setup.sh" "$PROJECT_ID"
```

実行前に [setup.sh](setup.sh) の内容を確認できます。スクリプトはAPIを有効化し、以下の設定を行います。GPUやVMは起動しません。サービスアカウントのJSON鍵、GitHubトークン、GCPのパスワードを入力したり、チャットに送ったりする必要はありません。

| 作成するもの | 用途 |
|---|---|
| `atg-gh` プールと `atg-actions` プロバイダ | GitHub OIDCで短期認証。対象リポジトリID、所有者ID、実行者ID、main、ワークフローのパス、手動実行またはpushイベント、GitHubホストランナーを照合 |
| `atg-launcher` とカスタムロール `atgGpuLauncher` | ActionsからVMを作成・監視・削除。専用バケットで結果を読み取り、起動記録を新規作成 |
| `atg-worker` | VMの実行用。専用バケットの `runs/` にオブジェクトを新規作成。既存の結果や起動記録の上書き・削除は不可 |
| `PROJECT_ID-atg4llm-PROJECT_NUMBER` | 米国の非公開バケット。公開防止と均一なバケットレベルアクセスを有効化。結果は作成から7日で削除対象。予算用の起動記録は保持 |

末尾に以下の2行が表示されます。実際に表示された2つの値を次節で使います。

```text
GCP_PROJECT_ID=atg-experiment-12345
GCP_PROJECT_NUMBER=123456789012
```

同じ設定で再実行できます。別用途の同名の設定や、想定外の権限がある場合は上書きせずに停止します。作成直後のIAMの反映待ちで失敗する場合は数分後にもう一度実行します。

## 3. GitHubに変数を2個登録する

1. 所有者 `tf1991-06` で [Settings → Secrets and variables → Actions → Variables](https://github.com/tf1991-06/ATG4LLM/settings/variables/actions) を開きます。
2. **New repository variable** を押します。Name に `GCP_PROJECT_ID`、Value に上で出た等号の右側だけを入力して保存します。
3. 同様に `GCP_PROJECT_NUMBER` を登録します。引用符・空白・等号は含めません。
4. [Settings → Actions → General](https://github.com/tf1991-06/ATG4LLM/settings/actions) でActionsが有効で、ワークフローに記載の GitHub 公式および Google 公式のアクションを使えることを確認します。組織の制限がある場合は管理者に確認してください。

この2項目は識別子です。秘密情報は登録しません。公開リポジトリのため識別子がログに表示される可能性があります。ワークフローを変更できる権限を持つ人を限定し、mainへの変更をレビューしてください。フォークや別の所有者に移す場合はOIDCの許可条件を見直す必要があります。

### チャットからの実行を許可する場合

同じ画面で3個目の変数 **ATG_REQUESTS** を追加します。次のどちらかを選びます。設定を変えただけでは起動しません。

| Value | チャットからの操作 |
|---|---|
| `private`（推奨） | 起動・監視が可能。結果は非公開バケットに保存。チャットで分析する場合は結果ZIPを取り込む操作が必要です |
| `summary` | 上記に加え、実行依頼で明示した場合に限り、集計CSV5個をGitHubの公開成果物にできます。チャット側で取得して分析できます |

変数を削除すると、ファイルによる起動が無効になります。GitHubで直接手動起動する方法は引き続き使えます。

**設定後の依頼例**

> 初回設定が完了しました。ATG4LLMでまずcheckを実行し、成功したら合計50米ドル以内で本実験を1回実行してください。結果は非公開のままにしてください。

公開を許容する場合は、変数に `summary` を指定したうえで「集計CSVの公開を許可します。結果を取得して分析してください」と明記します。GitHubの接続が所有者の実行として認識される必要があります。結果の公開は後から取り消してもダウンロード済みのコピーを回収できません。

**依頼の仕組み**　実行役は、所有者として現在のmainのコミットを確認し、`gcp/request.json` だけを1コミットで更新します。このファイル、実行ID、ログは公開されるため、個人情報・秘密情報は書き込みません。例は以下です。

```json
{
  "base_sha": "ここに更新直前のmainの40桁コミットSHA",
  "mode": "check",
  "zone": "us-central1-a",
  "gpus": "auto",
  "confirm": "",
  "publish_summary": false
}
```

本実行では `mode` を `run`、`confirm` を `RUN-ONCE` にして直前のSHAに更新します。所有者の初回push、単一の親、更新前のSHA、変更ファイル、入力値を認証権限のないジョブで検査します。ワークフローやプログラムを同時に変更したpush、強制push、PR、別ブランチ、古い依頼の再実行は起動対象になりません。OIDC側のイベント許可は手動実行とpushに限定し、ファイル検査と変数の確認はGitHub側が担当します。mainへの直接pushを禁止している場合は保護設定を維持して、以下の手動起動を利用してください。

## 4. 最初は check で確認する

チャットから依頼する場合、ここから先のGitHub画面操作は不要です。自分で起動する場合は次の手順です。

[Actions → ATG · Qwen on Google Cloud](https://github.com/tf1991-06/ATG4LLM/actions/workflows/atg-gcp.yml) を開き、**Run workflow** を選択します。ブランチは `main`、mode は `check`、gpus は `auto`、confirm は空欄、publish_summary はオフのまま実行します。

- `test` はオフラインテストです。ログのVM起動例や金額は模擬データです。
- `cloud` が緑で、ログに `Preflight passed` が出れば、OIDC、プロジェクトの対応、GPU割り当て、マシンタイプ、VMイメージ、ネットワーク、起動記録の状態を読み取れています。VMを作成せず、予算枠も消費しません。
- `cloud` が灰色なら実行者、ブランチ、イベントを確認してください。通常のpushや所有者以外ではスキップされます。
- この確認だけでは実在庫、VM作成の実効権限、VMからの外部ダウンロードやGPU演算の成功までは確認できません。

## 5. 料金を確認して本実行する

同じ画面で **Run workflow** をもう一度押し、次のように設定します。

| 入力 | 設定 |
|---|---|
| Branch | `main` |
| mode | `run` |
| gpus | `auto`。枠があれば2枚、1枚分なら直列。枚数固定も選択可 |
| zone | `us-central1-a` または `us-central1-c` |
| confirm | `RUN-ONCE` と大文字で入力 |
| publish_summary | 既定はオフ。集計CSVを公開してよい場合のみオン |

2枚なら1枚目で9B、2枚目で0.8B → 2B → 4Bを実行します。VMはどちらの構成でも1台です。GPUを使うジョブは並列起動せず、予算記録をCloud Storageに条件付きで1回だけ作成します。空き在庫がない場合も自動で別のVMを作りません。

| 項目 | 設定・見積もり |
|---|---|
| A100 80GB × 1 | `a2-ultragpu-1g`、単価例で3時間約15.21米ドル |
| A100 80GB × 2 | `a2-ultragpu-2g`、単価例で3時間約30.41米ドル |
| 時間制限 | ワーカー145分に準備と集計を含みます。監視は約166分、VMはGCP側でも3時間で削除する設定です |
| その他の料金 | 200GBの起動ディスク、外部IPv4、ネットワーク、Cloud Storage、税など |

**目標は累計50米ドル以内です。請求額の強制上限は設定されません。** 固定の料金例に15米ドルの余裕を加えて判定します。最新の[単価](https://cloud.google.com/products/compute/pricing/accelerator-optimized)と既発生額をご確認ください。[予算通知](https://console.cloud.google.com/billing/budgets)も推奨します。通知だけでは課金は止まりません。時間内の全経路完了は未確認です。

## 6. 結果を取り出す

起動時にActionsのログに表示される `runs/実行ID-試行番号` を控えます。成功時にはワーカーが全180経路を検査し、Actions側でもZIPのSHA-256、経路、統計表を検査します。[Cloud Storageのバケット](https://console.cloud.google.com/storage/browser)を開き、専用バケットの `runs/` から該当フォルダを選びます。

| ファイル | 内容 |
|---|---|
| `results.zip` | 成功時の全測定値、解析CSV、各層の更新量、検証記録。入力原文やモデルの重みは含みません |
| `status.json` | 終了状態。成功時のSHA-256または失敗時の終了コード |
| `progress/0001.zip` など | 実行中、約20分ごとに保存を試みる途中結果 |
| `partial.zip` | ワーカー失敗時に回収できた範囲の結果 |

**結果は7日以内に保存してください。** 削除処理は非同期で、ソフトデリートの保存料が追加される場合があります。公開を選んだ場合だけ、Actionsの実行画面の **Artifacts** に集計CSV5個を7日間保存します。公開リポジトリの閲覧者がダウンロードできるため、未発表の結果はオフのままにしてください。GitHubに原本ZIPをアップロードしません。

まず `analysis/status.csv` の `checks=20` と `matched=1` を確認します。満たさないモデルは参考値です。主指標は `analysis/summary.csv` の `ret`、差と信頼区間は `analysis/contrasts.csv` の `metric=ret` にあります。各モデルの全テキスト層でMLPのdown_projを誤差逆伝播なしで更新し、未保護の固定分類器で旧タスクの正解維持率を評価します。旧文の保護目標は1文・1層につきFP32の3値です。

## 7. 障害時の確認と停止

- **認証失敗**　変数名と値、所有者、ブランチを確認します。初回のIAM反映には時間がかかります。秘密鍵の作成や許可条件の緩和は不要です。
- **割り当て不足**　GPUの地域枠と全地域枠を確認します。在庫不足とは別に扱います。別ゾーンへの自動再試行はありません。
- **途中停止**　GitHubで **Cancel workflow** を押し、[VM一覧](https://console.cloud.google.com/compute/instances)でログの `atg-実行ID-試行番号` が消えたことを確認します。残っていれば名前とラベルを照合してそのVMのみ削除し、起動ディスクも確認します。ランナーの強制停止で後処理が動かなくてもGCP側の時間制限が残ります。
- **起動記録あり**　`budget/first-run.json` は途中失敗でも残ります。GCP管理者がVM・ディスクの残存、既発生額、予算残高、新しい実行の承認を確認するまで保持してください。次の予算を確保した場合のみ、管理者がこのオブジェクト単体を削除すると次の1回を受け付けます。別プロジェクトや以前の手動実行の費用は合算できません。
- **連携を停止**　実行中のVMを先に確認します。今後の新規の認証を無効にするには、Cloud Shellで下記を実行します。発行済みの短期トークンは期限まで有効な場合があります。

```bash
gcloud iam workload-identity-pools providers update-oidc atg-actions \
  --location=global --workload-identity-pool=atg-gh --disabled \
  --project=YOUR_PROJECT_ID
```

## 公式資料

[Google CloudのWorkload Identity連携](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines?hl=ja) · [GPU割り当て](https://docs.cloud.google.com/compute/resource-usage) · [VM実行時間の制限](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime) · [GitHubの変数](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-variables) · [手動起動](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
