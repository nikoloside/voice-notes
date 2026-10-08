// voice-notes をネイティブのウィンドウで動かすための薄い殻。
//
// 中身は今までどおり Python（録音・whisper・要約・ローカル Web）。この殻がやるのは
// 3 つだけ：
//   1. 空いているポートを選んで Python を子プロセスとして起こす
//   2. 立ち上がるのを待ってから、その URL をウィンドウに出す
//   3. ウィンドウを閉じたら Python も確実に終わらせる
//
// なぜ殻だけにするか：転写も要約も Python 側に積み上がっていて、Rust へ移すと
// 作り直しになる。見た目を「アプリらしく」するのが目的なので、中身はそのまま使う。

use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Emitter, Manager, WindowEvent};

/// 子プロセス。ウィンドウを閉じるときに確実に止めるため持っておく。
struct Backend(Mutex<Option<Child>>);

/// 使われていないポートを 1 つ借りる。
/// 固定の 8765 にすると、既に別の voice-notes が動いているときに黙って
/// そちらへ繋いでしまい、どちらを見ているのか分からなくなる。
fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8765)
}

/// バックエンドの起こし方。開発中と配布時で中身が違う。
enum Backend2 {
    /// リポジトリの `record-notes`（中で .venv を使う）。開発中はこちら。
    Repo(PathBuf),
    /// アプリに同梱した Python。`python/bin/python3 record_notes.py` を直に動かす。
    Bundled { python: PathBuf, script: PathBuf, dir: PathBuf },
}

/// どちらで動かすかを決める。
///
/// **同梱側では `record-notes`（bash の起動スクリプト）を使わない。**
/// あれは自分の隣の `.venv` を探す作りで、配布物には .venv が無いので必ず止まる。
/// 配布には場所を選ばない Python を同梱してあるので、それを直に呼ぶ。
fn pick_backend(app: &tauri::AppHandle) -> Option<Backend2> {
    // ① リポジトリの中を先に見る。開発中は必ず本体を使いたい。
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(p) = here.parent().and_then(|x| x.parent()).map(|x| x.join("record-notes")) {
        if p.is_file() && p.parent().map(|d| d.join(".venv/bin/python").is_file()).unwrap_or(false) {
            return Some(Backend2::Repo(p));
        }
    }
    // ② 同梱された Python（配布時）。
    if let Ok(dir) = app.path().resource_dir() {
        let b = dir.join("backend");
        let python = b.join("python").join("bin").join("python3");
        let script = b.join("record_notes.py");
        if python.is_file() && script.is_file() {
            return Some(Backend2::Bundled { python, script, dir: b });
        }
    }
    None
}

/// ログの置き場。`~/Library/Logs/voice-notes/app.log`。
/// 配布した先ではターミナルから起動しないので、ここを見てもらう。
fn log_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join("Library/Logs/voice-notes/app.log"))
}

/// 起動のたびに区切りを入れる。どこからが今回か分からないと読めない。
fn log_banner() {
    if let Some(p) = log_path() {
        if let Some(d) = p.parent() { let _ = std::fs::create_dir_all(d); }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
            use std::io::Write;
            let _ = writeln!(f, "\n==== 起動 {} UTC ====", chrono_now());
        }
    }
}

/// 外部クレートを増やしたくないので、時刻は自前で作る。
/// **UTC。** 地域時刻に直すには libc を呼ぶ必要があり、そこまでする値打ちが無い。
/// 読む人が誤解しないよう、書き出す側で "UTC" と添える。
fn chrono_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let s = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (days, rem) = (s / 86400, s % 86400);
    // 1970-01-01 からの通算日を素朴に年月日へ直す
    let (mut y, mut d) = (1970i64, days as i64);
    loop {
        let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        let n = if leap { 366 } else { 365 };
        if d < n { break; }
        d -= n; y += 1;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let ml = [31, if leap {29} else {28}, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut m = 0usize;
    while d >= ml[m] { d -= ml[m]; m += 1; }
    format!("{y:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            m + 1, d + 1, rem / 3600, (rem % 3600) / 60, rem % 60)
}

/// 立ち上がるまで待つ。whisper の読み込みがあるので数秒かかる。
fn wait_until_up(port: u16, limit: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

fn main() {
    log_banner();
    tauri::Builder::default()
        .manage(Backend(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            let port = free_port();

            let backend = match pick_backend(&handle) {
                Some(b) => b,
                None => {
                    // 黙って空のウィンドウを出さない。何が無いのかを画面に出す。
                    let _ = handle.emit("backend-error",
                        "バックエンドが見つかりません（同梱 Python もリポジトリの record-notes も）。");
                    return Ok(());
                }
            };

            let args = ["--no-browser", "--host", "127.0.0.1", "--port", &port.to_string()];
            let mut cmd = match &backend {
                Backend2::Repo(p) => {
                    let mut c = Command::new(p);
                    c.args(args);
                    c
                }
                Backend2::Bundled { python, script, dir } => {
                    let mut c = Command::new(python);
                    c.arg(script).args(args)
                     // graph.html は record_notes.py の隣から読まれる。
                     .current_dir(dir)
                     .env("PYTHONUNBUFFERED", "1")
                     // 同梱の site-packages 以外を見に行かせない。利用者の環境に
                     // 別の Python が入っていても、そちらへ混ざらないようにする。
                     .env("PYTHONNOUSERSITE", "1")
                     .env_remove("PYTHONPATH")
                     .env_remove("PYTHONHOME");
                    c
                }
            };
            let mut child = cmd
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;

            // Python 側のログを流す。問題が起きたとき、ウィンドウだけ見ていても
            // 原因が分からないのが一番困る。
            //
            // **ファイルにも残す。** 配布した先ではターミナルから起動しないので、
            // 標準出力へ出すだけでは誰も読めない。置き場は macOS の作法どおり
            // ~/Library/Logs/voice-notes/app.log。
            // stdout と stderr は別の型なので、読む部分だけ共通にする。
            let logfile = log_path();
            if let Some(dir) = logfile.as_ref().and_then(|p| p.parent()) {
                let _ = std::fs::create_dir_all(dir);
            }
            fn pump<R: std::io::Read + Send + 'static>(
                name: &'static str, pipe: Option<R>, to: Option<PathBuf>,
            ) {
                if let Some(p) = pipe {
                    std::thread::spawn(move || {
                        for line in BufReader::new(p).lines().map_while(Result::ok) {
                            println!("[backend:{name}] {line}");
                            if let Some(path) = to.as_ref() {
                                if let Ok(mut f) = std::fs::OpenOptions::new()
                                    .create(true).append(true).open(path)
                                {
                                    use std::io::Write;
                                    let _ = writeln!(f, "[{name}] {line}");
                                }
                            }
                        }
                    });
                }
            }
            pump("out", child.stdout.take(), logfile.clone());
            pump("err", child.stderr.take(), logfile.clone());
            app.state::<Backend>().0.lock().unwrap().replace(child);

            // whisper の読み込みを待つ。待たずに開くと接続エラーの画面が出る。
            let up = wait_until_up(port, Duration::from_secs(90));
            let url = format!("http://127.0.0.1:{port}/");

            let win = tauri::WebviewWindowBuilder::new(
                &handle,
                "main",
                tauri::WebviewUrl::External(url.parse().unwrap()),
            )
            .title("Voice Notes")
            .inner_size(1180.0, 820.0)
            .min_inner_size(860.0, 600.0)
            .build()?;

            if !up {
                let _ = win.eval(
                    "document.body.innerHTML = '<div style=\"font:14px -apple-system;padding:40px\">\
                     バックエンドが 90 秒以内に起動しませんでした。ターミナルのログを確認してください。</div>'",
                );
            }
            Ok(())
        })
        .on_window_event(|win, ev| {
            // ウィンドウを閉じたら Python も止める。残すと次回ポートを掴んだままになり、
            // 二重に動いていることに気づけない。
            if matches!(ev, WindowEvent::Destroyed) {
                if let Some(b) = win.app_handle().try_state::<Backend>() {
                    if let Some(mut c) = b.0.lock().unwrap().take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("failed to start Voice Notes");
}
