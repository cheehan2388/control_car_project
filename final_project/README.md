# Control Car Project

## System Flowchart

```mermaid
flowchart TD
    subgraph PI["Raspberry Pi：視覺感知與高階控制"]
        A["相機擷取影像"] --> B["灰階與 Gaussian Blur"]
        B --> C["Canny 邊緣偵測"]
        C --> D["ROI 與 HoughLinesP 找路線"]
        D --> E["計算道路中心偏移量"]
        E --> F["EMA 平滑偏移量"]
        F --> G["模糊控制器計算輪速差"]

        A --> H["Otsu 二值化與輪廓偵測"]
        H --> I["尋找三角形方向標記"]
        I --> J["根據尖端位置判斷左右"]
        J --> K["多幀計數更新轉彎狀態"]

        G --> L{"目前行駛模式"}
        K --> L

        L -- "巡線" --> M["依模糊輸出計算左右輪速"]
        L -- "右轉" --> N["左輪 70，右輪 -50"]
        L -- "左轉" --> O["左輪 -50，右輪 70"]

        M --> P["建立左右輪序列指令"]
        N --> P
        O --> P
    end

    P --> Q["USB Serial：115200 baud"]

    subgraph ARDUINO["Arduino：低階控制與安全保護"]
        Q --> R["解析左右輪速度"]
        R --> S["儲存要求輪速"]

        T["NewPing 超音波測距"] --> U{"障礙物距離小於 30 cm？"}
        S --> U

        U -- "是" --> V["左右馬達停止"]
        U -- "否" --> W["限制 PWM 範圍"]

        W --> X["設定馬達方向與 PWM"]
        X --> Y["TB6612 馬達驅動器"]
        Y --> Z["控制左右差速輪"]
    end
```

## System Description

本系統以 Raspberry Pi 作為高階控制器，負責相機影像處理、路線偏移估計、
三角形方向標記辨識，以及左右輪速度計算。

Raspberry Pi 透過 USB Serial 將輪速指令傳送給 Arduino。Arduino 作為低階
控制器，負責解析指令、輸出馬達方向與 PWM，並利用超音波感測器實現獨立的
障礙物安全保護。

## Main Program

- `final_project.py`：Raspberry Pi 端的視覺辨識與控制程式
- `motor_controller.cpp`：Arduino 端的馬達與超音波控制程式