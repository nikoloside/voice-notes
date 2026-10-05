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

/// リポジトリの中の `record-notes` を探す。
/// 開発中は app/src-tauri から 2 つ上、配布時はアプリに同梱したものを使う。
fn backend_script(app: &tauri::AppHandle) -> Option<PathBuf> {
    // ① リポジトリの中を先に見る。
    //    `record-notes` は自分の置き場所を基準に .venv を探すので、同梱コピーを
    //    先に拾うと「venv が無い」で止まる（実際に踏んだ）。開発中は必ず本体を使う。
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(p) = here.parent().and_then(|x| x.parent()).map(|x| x.join("record-notes")) {
        if p.is_file() && p.parent().map(|d| d.join(".venv/bin/python").is_file()).unwrap_or(false) {
            return Some(p);
        }
    }
    // ② 同梱されたもの（配布時）。venv ごと同梱できるようになったらこちらが使われる。
    if let Ok(dir) = app.path().resource_dir() {
        let p = dir.join("backend").join("record-notes");
        if p.is_file() {
            return Some(p);
        }
    }
    None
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
    tauri::Builder::default()
        .manage(Backend(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            let port = free_port();

            let script = match backend_script(&handle) {
                Some(p) => p,
                None => {
                    // 黙って空のウィンドウを出さない。何が無いのかを画面に出す。
                    let _ = handle.emit("backend-error",
                        "record-notes が見つかりません。リポジトリの中から起動してください。");
                    return Ok(());
                }
            };

            let mut child = Command::new(&script)
                .args(["--no-browser", "--host", "127.0.0.1", "--port", &port.to_string()])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;

            // Python 側のログを殻のログにも流す。問題が起きたとき、
            // ウィンドウだけ見ていても原因が分からないのが一番困る。
            // stdout と stderr は別の型なので、読む部分だけ共通にする
            fn pump<R: std::io::Read + Send + 'static>(name: &'static str, pipe: Option<R>) {
                if let Some(p) = pipe {
                    std::thread::spawn(move || {
                        for line in BufReader::new(p).lines().map_while(Result::ok) {
                            println!("[backend:{name}] {line}");
                        }
                    });
                }
            }
            pump("out", child.stdout.take());
            pump("err", child.stderr.take());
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
