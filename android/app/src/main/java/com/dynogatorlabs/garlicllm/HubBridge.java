package com.dynogatorlabs.garlicllm;

import android.app.Activity;
import android.media.MediaPlayer;
import android.media.MediaRecorder;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ConcurrentHashMap;

public class HubBridge {
    private final Activity activity;
    private final WebView web;
    private final ConcurrentHashMap<String, HttpURLConnection> inflight = new ConcurrentHashMap<>();
    private MediaRecorder recorder;
    private File micFile;
    private MediaPlayer player;

    HubBridge(Activity activity, WebView web) {
        this.activity = activity;
        this.web = web;
    }

    @JavascriptInterface
    public void request(String id, String kind, String payloadJson) {
        new Thread(() -> {
            try {
                JSONObject payload = new JSONObject(payloadJson == null ? "{}" : payloadJson);
                if ("http".equals(kind)) {
                    http(id, payload, false);
                } else if ("sse".equals(kind)) {
                    http(id, payload, true);
                } else if ("micStart".equals(kind)) {
                    startMic();
                    ok(id, "{\"ok\":true}");
                } else if ("micStop".equals(kind)) {
                    String text = stopMic(payload.optString("url", ""), payload.optString("token", ""));
                    ok(id, new JSONObject().put("text", text).toString());
                } else if ("speak".equals(kind)) {
                    speak(payload.optString("url", ""), payload.optString("token", ""), payload.optString("text", ""), payload.optString("voice", "piper:auto_bilingual"));
                    ok(id, "{\"ok\":true}");
                } else {
                    fail(id, "Unknown call");
                }
            } catch (Exception error) {
                fail(id, error.getMessage() == null ? "Hub call failed" : error.getMessage());
            }
        }, "garlic-" + kind).start();
    }

    @JavascriptInterface
    public void cancel(String id) {
        HttpURLConnection connection = inflight.remove(id);
        if (connection != null) {
            connection.disconnect();
        }
    }

    private void http(String id, JSONObject payload, boolean stream) throws Exception {
        String method = payload.optString("method", "GET");
        String url = payload.optString("url", "");
        String token = payload.optString("token", "");
        String body = payload.isNull("body") ? null : payload.optString("body", null);
        int timeout = payload.optInt("timeoutMs", stream ? 300000 : 12000);
        checkUrl(url);

        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        inflight.put(id, connection);
        try {
            connection.setConnectTimeout(6000);
            connection.setReadTimeout(timeout);
            connection.setRequestMethod(method);
            connection.setRequestProperty("Accept", stream ? "text/event-stream" : "application/json");
            if (token != null && !token.isEmpty()) {
                connection.setRequestProperty("X-Garlic-Token", token);
            }
            if (body != null && ("POST".equals(method) || "PUT".equals(method))) {
                byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
                connection.setDoOutput(true);
                connection.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                try (OutputStream out = connection.getOutputStream()) {
                    out.write(bytes);
                }
            }
            int status = connection.getResponseCode();
            InputStream in = status >= 400 ? connection.getErrorStream() : connection.getInputStream();
            if (in == null) {
                ok(id, new JSONObject().put("status", status).put("body", "").toString());
                return;
            }
            if (!stream || status >= 400) {
                String text = readAll(in);
                ok(id, new JSONObject().put("status", status).put("body", text).toString());
                return;
            }
            byte[] buf = new byte[2048];
            StringBuilder line = new StringBuilder();
            int n;
            while ((n = in.read(buf)) >= 0) {
                if (!inflight.containsKey(id)) break;
                String chunk = new String(buf, 0, n, StandardCharsets.UTF_8);
                for (int i = 0; i < chunk.length(); i++) {
                    char c = chunk.charAt(i);
                    if (c == '\n') {
                        emitChunk(id, line.toString());
                        line.setLength(0);
                    } else if (c != '\r') {
                        line.append(c);
                    }
                }
            }
            if (line.length() > 0) emitChunk(id, line.toString());
            ok(id, new JSONObject().put("status", status).put("body", "").toString());
        } finally {
            inflight.remove(id);
            connection.disconnect();
        }
    }

    private void startMic() throws Exception {
        stopRecorder();
        micFile = new File(activity.getCacheDir(), "ptt.m4a");
        if (micFile.exists() && !micFile.delete()) {
            micFile = new File(activity.getCacheDir(), "ptt-" + System.currentTimeMillis() + ".m4a");
        }
        MediaRecorder next = new MediaRecorder();
        next.setAudioSource(MediaRecorder.AudioSource.MIC);
        next.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4);
        next.setAudioEncoder(MediaRecorder.AudioEncoder.AAC);
        next.setAudioSamplingRate(16000);
        next.setOutputFile(micFile.getAbsolutePath());
        next.prepare();
        next.start();
        recorder = next;
    }

    private String stopMic(String hubBase, String token) throws Exception {
        stopRecorder();
        if (micFile == null || !micFile.exists() || micFile.length() < 32) {
            throw new IllegalStateException("No audio captured. Hold the mic, then release.");
        }
        checkUrl(hubBase);
        String url = trimSlash(hubBase) + "/v1/audio/transcriptions";
        checkUrl(url);
        String boundary = "----garlic" + System.currentTimeMillis();
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        try {
            connection.setConnectTimeout(6000);
            connection.setReadTimeout(30000);
            connection.setRequestMethod("POST");
            connection.setDoOutput(true);
            connection.setRequestProperty("Accept", "application/json");
            connection.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);
            if (token != null && !token.isEmpty()) {
                connection.setRequestProperty("X-Garlic-Token", token);
            }
            try (OutputStream out = connection.getOutputStream()) {
                String head = "--" + boundary + "\r\n"
                        + "Content-Disposition: form-data; name=\"file\"; filename=\"ptt_capture.m4a\"\r\n"
                        + "Content-Type: audio/mp4\r\n\r\n";
                out.write(head.getBytes(StandardCharsets.UTF_8));
                try (FileInputStream in = new FileInputStream(micFile)) {
                    byte[] buf = new byte[8192];
                    int n;
                    while ((n = in.read(buf)) >= 0) out.write(buf, 0, n);
                }
                out.write(("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
            }
            int status = connection.getResponseCode();
            InputStream in = status >= 400 ? connection.getErrorStream() : connection.getInputStream();
            String text = in == null ? "" : readAll(in);
            if (status >= 400) throw new IllegalStateException(text.isEmpty() ? "Voice daemon returned " + status : text);
            JSONObject json = new JSONObject(text);
            return json.optString("text", "");
        } finally {
            connection.disconnect();
        }
    }

    private void speak(String hubBase, String token, String text, String voice) throws Exception {
        if (text == null || text.trim().isEmpty()) return;
        checkUrl(hubBase);
        String url = trimSlash(hubBase) + "/v1/audio/speech";
        JSONObject body = new JSONObject().put("input", text.length() > 500 ? text.substring(0, 500) : text).put("voice", voice);
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        try {
            connection.setConnectTimeout(6000);
            connection.setReadTimeout(30000);
            connection.setRequestMethod("POST");
            connection.setDoOutput(true);
            connection.setRequestProperty("Accept", "audio/wav");
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            if (token != null && !token.isEmpty()) connection.setRequestProperty("X-Garlic-Token", token);
            byte[] bytes = body.toString().getBytes(StandardCharsets.UTF_8);
            try (OutputStream out = connection.getOutputStream()) {
                out.write(bytes);
            }
            int status = connection.getResponseCode();
            InputStream in = status >= 400 ? connection.getErrorStream() : connection.getInputStream();
            if (status >= 400 || in == null) {
                String err = in == null ? "" : readAll(in);
                throw new IllegalStateException(err.isEmpty() ? "Speech failed " + status : err);
            }
            File wav = new File(activity.getCacheDir(), "tts.wav");
            try (FileOutputStream out = new FileOutputStream(wav)) {
                byte[] buf = new byte[8192];
                int n;
                while ((n = in.read(buf)) >= 0) out.write(buf, 0, n);
            }
            activity.runOnUiThread(() -> play(wav));
        } finally {
            connection.disconnect();
        }
    }

    private void play(File wav) {
        try {
            if (player != null) {
                player.release();
                player = null;
            }
            MediaPlayer next = new MediaPlayer();
            next.setDataSource(wav.getAbsolutePath());
            next.prepare();
            next.start();
            player = next;
        } catch (Exception ignored) {
            // speech is best-effort
        }
    }

    private void stopRecorder() {
        MediaRecorder current = recorder;
        recorder = null;
        if (current == null) return;
        try {
            current.stop();
        } catch (Exception ignored) {
            // already stopped or too short
        }
        try {
            current.release();
        } catch (Exception ignored) {
            // release is best-effort
        }
    }

    private static void checkUrl(String url) throws Exception {
        URL parsed = new URL(url);
        String protocol = parsed.getProtocol();
        if (!"http".equals(protocol) && !"https".equals(protocol)) {
            throw new IllegalArgumentException("Hub address must be http or https");
        }
        if (parsed.getHost() == null || parsed.getHost().isEmpty()) {
            throw new IllegalArgumentException("Hub address is missing a host");
        }
    }

    private static String trimSlash(String url) {
        if (url.endsWith("/")) return url.substring(0, url.length() - 1);
        return url;
    }

    private static String readAll(InputStream in) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = in.read(buf)) >= 0) out.write(buf, 0, n);
        return out.toString(StandardCharsets.UTF_8.name());
    }

    private void emitChunk(String id, String line) {
        eval("window.garlicChunk(" + JSONObject.quote(id) + "," + JSONObject.quote(line) + ")");
    }

    private void ok(String id, String json) {
        eval("window.garlicResult(" + JSONObject.quote(id) + ",true," + JSONObject.quote(json) + ")");
    }

    private void fail(String id, String message) {
        eval("window.garlicResult(" + JSONObject.quote(id) + ",false," + JSONObject.quote(message == null ? "failed" : message) + ")");
    }

    private void eval(String js) {
        activity.runOnUiThread(() -> {
            if (web != null) web.evaluateJavascript(js, null);
        });
    }
}
