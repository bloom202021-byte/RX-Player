package com.rexplayer.player;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(ImmersiveModePlugin.class);
        super.onCreate(savedInstanceState);
        ImmersiveModePlugin.hideSystemBars(getWindow());
    }

    @Override
    public void onResume() {
        super.onResume();
        ImmersiveModePlugin.hideSystemBars(getWindow());
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            ImmersiveModePlugin.hideSystemBars(getWindow());
        }
    }
}
