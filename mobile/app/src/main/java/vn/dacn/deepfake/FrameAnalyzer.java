package vn.dacn.deepfake;

import org.json.JSONObject;

interface FrameAnalyzer {
    JSONObject predict(byte[] jpeg, int rotation) throws Exception;
}
