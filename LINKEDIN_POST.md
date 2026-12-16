DoorSense AI v2: Smart Store Footfall, Occupancy & Dwell-Time Analytics 🚀

I upgraded my computer-vision system that counts shoppers entering and leaving a store and measures how long they stay at the entrance, using a single CCTV camera. Version 2 turns it from a counter into a small analytics product.

🔹 What it does
👤 Person detection with YOLO26
🎯 Multi-object tracking with BoT-SORT + ReID
🆔 Persistent visitor IDs, with ID stitching that repairs tracker ID switches
🚪 Two-line virtual gate for IN / OUT counting (turn-backs are ignored, jitter is filtered)
⏱️ Door-zone dwell time per visitor: average, median, max and live timers

🆕 New in v2
🏬 Live occupancy ("people inside") and peak occupancy
🚨 Capacity and loitering alerts, with webhook support
🔥 Dwell heatmap of the entrance
📊 Streamlit dashboard and a daily HTML report
🗄️ SQLite + CSV logs, plus an audit snapshot for every count
🕶️ Optional privacy blur on saved snapshots
🎛️ Click-to-calibrate tool and RTSP support with auto-reconnect
🧪 Model-free simulator and 23 automated tests

The part I'm happiest with: tests that script awkward situations (people turning back between the lines, loiterers, tracker ID switches mid-crossing) and prove the counts stay correct.

🛠️ Python | YOLO26 | BoT-SORT | OpenCV | NumPy | SQLite | Streamlit

#ComputerVision #AI #YOLO26 #ObjectTracking #MultiObjectTracking #BoTSORT #OpenCV #Python #DeepLearning #VideoAnalytics #PeopleCounting #FootfallAnalytics #RetailAnalytics #RetailAI #SmartRetail #DwellTime #CCTV #Streamlit #VisionAI #AIEngineering
