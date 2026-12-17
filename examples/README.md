<!-- env:examples begin -->
## env 共通 Example

修正は env に提案してください。各リポジトリでは直接編集しません。

実装の参考にする関数集です。実行前に承認済みの条件と依存関係を確認してください。
一部の例は lib/research_runtime が必要です。同期時にライブラリやモデルは追加しません。

| Example | 用途 | 検証の状況 |
|---|---|---|
| [benchmark_judge](benchmark_judge/example.py) | 標準ベンチマークと独自の LLM 判定を承認済みの設定で行う | 構文の確認と単体テストのみ（実機では未確認） |
| [cpu_jsonl](cpu_jsonl/example.py) | CPU とスレッド数を割り当て、JSONL を並列処理して進捗を残す | 構文の確認と単体テストのみ（実機では未確認） |
| [entrez_retry](entrez_retry/example.py) | Entrez の照会回数を共有し、待ち時間と再試行を記録する | 構文の確認と単体テストのみ（実機では未確認） |
| [likelihood_scoring](likelihood_scoring/example.py) | HF の因果言語モデルで対数尤度を計算し、OOM 時に batch を縮める | 構文の確認と単体テストのみ（実機では未確認） |
| [llm_batch_generation](llm_batch_generation/example.py) | vLLM の非同期生成で回答ごとに保存する。一括生成にも対応 | 構文の確認と単体テストのみ（実機では未確認） |
| [minhash_dedup](minhash_dedup/example.py) | 同じ Slurm array 分担内で MinHash による重複候補を探す | 構文の確認と単体テストのみ（実機では未確認） |
| [paired_bootstrap](paired_bootstrap/example.py) | 対応のある差の信頼区間を算出し、図にする | 構文の確認と単体テストのみ（実機では未確認） |
| [pubmed_stream](pubmed_stream/example.py) | PubMed XML を順に読み、更新と削除を PMID ごとに反映する | 構文の確認と単体テストのみ（実機では未確認） |
| [table_preprocess_sharded](table_preprocess_sharded/example.py) | Slurm array で Parquet を分割処理し、ID を照合して DuckDB で集計する | 構文の確認と単体テストのみ（実機では未確認） |
| [table_search](table_search/example.py) | 表のスキーマを検査し、埋め込みと文字列の類似度を調べる | 構文の確認と単体テストのみ（実機では未確認） |
| [text_pipeline](text_pipeline/example.py) | 文字の正規化、文分割、圧縮、キャッシュの照合を行う | 構文の確認と単体テストのみ（実機では未確認） |
| [train_checkpoint_resume](train_checkpoint_resume/example.py) | 設定と seed を記録し、学習を epoch の境界から再開する | 構文の確認と単体テストのみ（実機では未確認） |
| [verified_staging](verified_staging/example.py) | 割当後に固定入力を scratch にコピーし、SHA-256 と実行環境を照合する | 構文の確認と単体テストのみ（実機では未確認） |
<!-- env:examples end -->
