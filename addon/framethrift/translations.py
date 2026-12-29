# SPDX-License-Identifier: GPL-2.0-or-later
TR = {
    "Render Animation": "Animasyonu Çiz",
    "Start Over": "Baştan Başla",
    "Continue": "Devam Et",
    "Stop": "Durdur",
    "Fix": "Düzelt",
    "Open Folder": "Klasörü Aç",
    "Open Log": "Kaydı Aç",
    "Output": "Çıktı",
    "Tolerance": "Hata Payı",
    "Key Interval": "Ana Kare Arası",
    "Turn Off Motion Blur": "Hareket Bulanıklığını Kapat",
    "Turn Off Compositing": "Compositor'ı Kapat",
    "Turn Off Sequencer": "Video Düzenleyiciyi Kapat",
    "Turn Off Burned-In Text": "Resme Yazılan Bilgiyi Kapat",
    "Turn Off Stereoscopy": "Stereoyu Kapat",
    "Switch to Cycles": "Cycles'a Geç",
    "Render the frame range in the background. You can keep working in Blender":
        "Kare aralığını arka planda çizer. Bu sırada Blender'da çalışmaya devam edebilirsin",
    "Render the missing frames, with the scene as it was when the render was started":
        "Eksik kareleri, çizim başlatıldığı andaki sahneyle çizer",
    "Stop rendering. Finished frames are kept and you can continue later":
        "Çizimi durdurur. Biten kareler kalır, sonra devam edebilirsin",
    "Change this scene setting. You can undo it": "Bu sahne ayarını değiştirir. Geri alabilirsin",
    "Open in the system's file browser or text editor": "Dosya gezgininde veya metin düzenleyicide açar",
    "Folder for the finished frames. Empty: a new folder next to the .blend file":
        "Biten karelerin klasörü. Boşsa .blend dosyasının yanında yeni bir klasör açılır",
    "Difference from the real picture at which an area is rendered again. Lower is stricter and slower":
        "Bir bölgenin yeniden çizilmesi için gerçek görüntüden ne kadar sapması gerektiği. Düşük değer daha titiz ve yavaştır",
    "Longest distance between two fully rendered frames": "Baştan sona çizilen iki kare arasındaki en uzun mesafe",
    "Start over?": "Baştan başlansın mı?",
    "Delete and Start Over": "Sil ve Baştan Başla",
    "The frames framethrift rendered into this folder will be deleted": "framethrift'in bu klasöre çizdiği kareler silinecek",
    "{n} of {total} frames": "{total} karenin {n} tanesi bitti",
    "about {time} left": "yaklaşık {time} kaldı",
    "Estimating time": "Süre hesaplanıyor",
    "{s} s": "{s} sn",
    "{m} min {s} s": "{m} dk {s} sn",
    "{h} h {m} min": "{h} sa {m} dk",
    "{total} frames finished in {time}": "{total} kare {time} içinde bitti",
    "About {speed}x as fast as a normal render (estimate: {time})": "Normal çizimin yaklaşık {speed} katı hızda (normal çizim tahmini: {time})",
    "No time saved: a normal render would take about {time} (estimate)": "Zaman kazandırmadı: normal çizim yaklaşık {time} sürerdi (tahmin)",
    "Too few full frames to estimate the speed": "Hızı tahmin etmek için yeterli tam kare yok",
    "{share}% of the pixels were rendered": "Piksellerin %{share} kadarı çizildi",
    "Rendering failed: {reason}": "Çizim başarısız: {reason}",
    "Save the file first, or choose an output folder": "Önce dosyayı kaydet veya bir çıktı klasörü seç",
    "This folder belongs to another scene. Choose another output folder": "Bu klasör başka bir sahneye ait. Başka bir çıktı klasörü seç",
    "The folder already has a file named {name}. Choose another output folder": "Klasörde zaten {name} adlı bir dosya var. Başka bir çıktı klasörü seç",
    "There is nothing to continue in this folder": "Bu klasörde devam edilecek bir çizim yok",
    "Not found: {path}": "Bulunamadı: {path}",
    "rigid bodies": "katı cisimler",
    "This scene is not rendered with Cycles. framethrift only speeds up Cycles": "Bu sahne Cycles ile çizilmiyor. framethrift yalnızca Cycles'ı hızlandırır",
    "The scene has no camera": "Sahnede kamera yok",
    "Only perspective and orthographic cameras are supported": "Yalnız perspektif ve ortografik kameralar destekleniyor",
    "Motion blur is not supported. The frames would come out sharp, so nothing is rendered":
        "Hareket bulanıklığı desteklenmiyor. Kareler net çıkacağı için çizim başlatılmıyor",
    "Compositor nodes are not supported. Turn them off here and apply them to the finished frames":
        "Compositor düğümleri desteklenmiyor. Burada kapat, sonra biten karelere uygula",
    "The Video Sequencer has strips, so Blender would render those instead of the scene":
        "Video düzenleyicide şeritler var, Blender sahne yerine onları çizer",
    "Burned-in text (Metadata) would be repeated all over the picture": "Resme yazılan bilgi (Metadata) görüntünün her yerinde tekrarlanırdı",
    "Stereoscopy is not supported": "Stereo çizim desteklenmiyor",
    "The frame range is empty": "Kare aralığı boş",
    "Bake the physics first, frames are not rendered in order: {names}": "Önce fiziği bake et, kareler sırayla çizilmiyor: {names}",
    "Physics baked to a disk cache is not supported. Turn off Disk Cache and bake again: {names}":
        "Diske kaydedilen fizik desteklenmiyor. Disk Cache'i kapatıp yeniden bake et: {names}",
    "The render region is ignored, whole frames are rendered": "Çizim bölgesi yok sayılır, karelerin tamamı çizilir",
    "Frame step is ignored, every frame is rendered": "Kare atlama yok sayılır, her kare çizilir",
    "Freestyle lines are untested, check the result": "Freestyle çizgileri denenmedi, sonucu kontrol et",
    "The result is always 8-bit PNG images": "Sonuç her zaman 8 bit PNG resimleridir",
}
DICT = {"tr_TR": {(ctx, k): v for k, v in TR.items() for ctx in ("*", "Operator")}}
DICT["tr"] = DICT["tr_TR"]
