import org.bytedeco.qvac_grid.QvacEngine;
public class QvacSmoke {
  public static void main(String[] args) throws Exception {
    String dir = args[0];
    System.out.println("== QVAC SMOKE dir=" + dir + " ==");
    String[][] tries = {{dir, "", ""}, {"", dir, ""}, {dir, dir, ""}};
    for (String[] t : tries) {
      try (QvacEngine e = new QvacEngine(t[0], t[1], t[2])) {
        System.out.println("ctor ok a=["+t[0]+"] b=["+t[1]+"] c=["+t[2]+"] ready=" + e.ready());
        String out = e.generate("你好，请简单介绍一下自己。", 16, 0.0, 1.0);
        System.out.println("GENERATE_OK out=" + (out==null?"null":out.substring(0, Math.min(200, out.length()))));
        System.out.println("QVAC_SMOKE_PASS"); return;
      } catch (Throwable ex) {
        System.out.println("ctor/generate fail a=["+t[0]+"] b=["+t[1]+"] : " + ex);
      }
    }
    System.out.println("QVAC_SMOKE_FAIL");
  }
}
