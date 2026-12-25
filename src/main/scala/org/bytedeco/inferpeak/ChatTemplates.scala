package org.bytedeco.inferpeak

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import org.json.JSONObject

/** Prompt / chat-template rendering for every supported model family.
  *
  * One entry point (`ChatTemplates.render`) renders HF-style
  * `apply_chat_template(messages, add_generation_prompt=...)` output for:
  * Qwen3 (incl. the "Qwen4" alias used by older inferpeak code), Qwen3-VL,
  * Qwen2.5-Omni (image+audio+video), DeepSeek-V2, DeepSeek-V3, GLM-4,
  * GLM-4.5/GLM-4-MoE, Kimi K2, Kimi-VL, MiniMax, MiMo, MiMo-VL, Claude
  * (legacy text format), Gemma (the open-weight proxy for the Gemini API
  * turn format) and GPT-OSS/Harmony.
  *
  * Rendering rules were taken from each family's official
  * `tokenizer_config.json` / `chat_template.jinja` (transformers Jinja):
  *   Qwen/Qwen3-*, Qwen/Qwen3-VL-*, Qwen/Qwen2.5-Omni-*,
  *   deepseek-ai/DeepSeek-V2-Lite-Chat, deepseek-ai/DeepSeek-V3,
  *   THUDM/glm-4-9b-chat, zai-org/GLM-4.5 (+GLM-4-MoE sharing it),
  *   moonshotai/Kimi-VL-A3B-Instruct (Kimi-K2 uses the same im_* skeleton
  *   without the media block), MiniMaxAI/MiniMax-Text-01,
  *   XiaomiMiMo/MiMo-7B-RL, XiaomiMiMo/MiMo-VL-7B-RL,
  *   openai/gpt-oss-* (Harmony).
  * Claude and Gemini have no tokenizer Jinja template (hosted Messages /
  * contents APIs); their renderers produce the equivalent plain-text turn
  * format documented at Anthropic/Google ("Human/Assistant", "user/model").
  *
  * Callers must not hand-splice `<|im_start|>` etc. anymore: build
  * [[ChatMsg]]s (text and/or [[ContentPart]]s) and render. When a local
  * checkpoint directory is available, [[renderForDir]] first detects the
  * family from config/tokenizer tokens, so GGUF-style dirs without a
  * tokenizer_config still render correctly.
  *
  * Multimodal placeholders rendered here are exactly the special tokens
  * the processors expand/merge (image_pad/audio/video spans are located
  * by [[Multimodal]] / the VL processor from these tokens).
  */
object ChatTemplates:

  enum Family:
    case Qwen3, Qwen3VL, QwenOmni, DeepSeekV2, DeepSeekV3, Glm4, Glm45,
         Kimi, KimiVL, MiniMax, MiMo, MiMoVL, Claude, Gemma, GptOss

  sealed trait ContentPart
  final case class TextPart(text: String) extends ContentPart
  final case class ImagePart(ref: String = "") extends ContentPart
  final case class AudioPart(ref: String = "") extends ContentPart
  final case class VideoPart(ref: String = "") extends ContentPart

  final case class ChatMsg(
      role: String,
      text: String = null,
      parts: Seq[ContentPart] = Nil,
      reasoningContent: String = null,
      toolCalls: Seq[String] = Nil):
    def hasParts: Boolean = parts.nonEmpty
    /** Plain-scalar content (Jinja `message.content` when it is a string). */
    def scalar: String =
      if text != null then text
      else parts.collect { case TextPart(t) => t }.mkString

  final case class Options(
      addGenerationPrompt: Boolean = true,
      enableThinking: Option[Boolean] = None,
      addVisionId: Boolean = false,
      addAudioId: Boolean = false,
      currentDate: String = java.time.LocalDate.now().toString,
      modelIdentity: String = "You are ChatGPT, a large language model trained by OpenAI.",
      reasoningEffort: String = "medium")

  def text(msg: String, role: String = "user"): ChatMsg = ChatMsg(role, text = msg)
  def userText(s: String): Seq[ChatMsg] = Seq(ChatMsg("user", text = s))
  def systemText(s: String): Seq[ChatMsg] = Seq(ChatMsg("system", text = s))
  def chat(msgs: ChatMsg*): Seq[ChatMsg] = msgs.toSeq
  def userWithImage(caption: String): Seq[ChatMsg] =
    Seq(ChatMsg("user", parts = Seq(ImagePart(), TextPart(caption))))
  def userWithAudio(caption: String): Seq[ChatMsg] =
    Seq(ChatMsg("user", parts = Seq(AudioPart(), TextPart(caption))))
  def userWithVideo(caption: String): Seq[ChatMsg] =
    Seq(ChatMsg("user", parts = Seq(VideoPart(), TextPart(caption))))
  def userWithParts(parts: ContentPart*): Seq[ChatMsg] = Seq(ChatMsg("user", parts = parts.toSeq))

  // ---- special-token placeholders per family: (image, audio, video) ----
  def placeholders(f: Family): (String, String, String) = f match
    case Family.Qwen3VL | Family.MiMoVL => ("<|vision_start|><|image_pad|><|vision_end|>", "<|audio_pad|>", "<|vision_start|><|video_pad|><|vision_end|>")
    case Family.QwenOmni => ("<|vision_bos|><|IMAGE|><|vision_eos|>", "<|audio_bos|><|AUDIO|><|audio_eos|>", "<|vision_bos|><|VIDEO|><|vision_eos|>")
    case Family.KimiVL => ("<|media_start|>image<|media_content|><|media_pad|><|media_end|>", "<|media_start|>audio<|media_content|><|media_pad|><|media_end|>", "<|media_start|>video<|media_content|><|media_pad|><|media_end|>")
    case Family.Glm4 | Family.Glm45 => ("<|begin_of_image|><|image|><|end_of_image|>", "<|begin_of_audio|><|end_of_audio|>", "<|begin_of_video|><|video|><|end_of_video|>")
    case Family.Gemma => ("<image>", "<audio>", "<video>")
    case _ => ("<|image_pad|>", "<|audio_pad|>", "<|video_pad|>")

  def generationSuffix(f: Family, o: Options = Options()): String = f match
    case Family.Qwen3 | Family.Qwen3VL | Family.QwenOmni | Family.MiMo | Family.MiMoVL =>
      "<|im_start|>assistant\n" + (if o.enableThinking.contains(false) && f == Family.Qwen3 then "<think>\n\n</think>\n\n" else "")
    case Family.DeepSeekV2 => "Assistant:"
    case Family.DeepSeekV3 => "<｜Assistant｜>"
    case Family.Glm4 => "<|assistant|>"
    case Family.Glm45 => " <|assistant|>" + (if o.enableThinking.contains(false) then "\n " else "")
    case Family.Kimi | Family.KimiVL => "<|im_assistant|>assistant<|im_middle|>"
    case Family.MiniMax => "<beginning_of_sentence>ai name=assistant\n"
    case Family.Claude => "\n\nAssistant:"
    case Family.Gemma => "<start_of_turn>model\n"
    case Family.GptOss => "<|start|>assistant\n"

  /** Official default system prompt inserted by the Jinja when the first
    * message is not a system message (None = the template inserts none). */
  def defaultSystem(f: Family): Option[String] = f match
    case Family.QwenOmni | Family.KimiVL => Some("You are a helpful assistant.")
    case Family.MiMo => Some("You are a helpful assistant.")
    case Family.MiMoVL => Some("You are MiMo, an AI assistant developed by Xiaomi.")
    case _ => None

  private def partsText(f: Family, m: ChatMsg): String =
    val (img, aud, vid) = placeholders(f)
    m.parts.map {
      case TextPart(t) => t
      case ImagePart(_) => img
      case AudioPart(_) => aud
      case VideoPart(_) => vid
    }.mkString

  private def contentText(f: Family, m: ChatMsg): String =
    if m.hasParts then partsText(f, m) else m.scalar

  // ============================ renderers ============================

  /** ChatML shared by Qwen3 / Qwen3-VL / MiMo / MiMo-VL (no tools block;
    * tool calls are appended as `<tool_call>` JSON lines like the Jinja). */
  private def renderChatML(f: Family, msgs: Seq[ChatMsg], o: Options, vl: Boolean, defaultSys: Option[String]): String =
    val sb = new StringBuilder
    var rest = msgs
    if rest.headOption.exists(_.role == "system") then
      val sys = rest.head.scalar
      sb.append("<|im_start|>system\n").append(sys).append("<|im_end|>\n")
      rest = rest.tail
    else
      defaultSys.foreach(d => sb.append("<|im_start|>system\n").append(d).append("<|im_end|>\n"))
    var imgN = 0; var vidN = 0
    for m <- rest do
      m.role match
        case "user" =>
          sb.append("<|im_start|>user\n")
          if vl && m.hasParts then
            for p <- m.parts do p match
              case ImagePart(_) => imgN += 1; if o.addVisionId then sb.append(s"Picture $imgN: "); sb.append("<|vision_start|><|image_pad|><|vision_end|>")
              case VideoPart(_) => vidN += 1; if o.addVisionId then sb.append(s"Video $vidN: "); sb.append("<|vision_start|><|video_pad|><|vision_end|>")
              case AudioPart(_) => sb.append("<|audio_pad|>")
              case TextPart(t) => sb.append(t)
          else if vl then sb.append(m.scalar)
          else sb.append(contentText(f, m))
          sb.append("<|im_end|>\n")
        case "assistant" =>
          if f == Family.Qwen3 then
            // Qwen3 official: reasoning is re-emitted inside <think> only
            // for the trailing assistant turn(s) after the last user query.
            val lastQ = msgs.lastIndexWhere(x => x.role == "user" && x.text != null)
            val idx = msgs.indexOf(m)
            val rc = Option(m.reasoningContent).getOrElse("")
            sb.append("<|im_start|>assistant\n")
            if idx > lastQ && (msgs.last == m || rc.nonEmpty) && (isQwen3PostQuery(msgs, m))
              && (rc.nonEmpty || msgs.last == m) then
              sb.append("<think>\n").append(rc.stripPrefix("\n").stripSuffix("\n")).append("\n</think>\n\n").append(m.scalar.stripPrefix("\n"))
            else sb.append(m.scalar)
          else sb.append("<|im_start|>assistant\n").append(contentText(f, m))
          for tc <- m.toolCalls do sb.append("\n<tool_call>\n").append(tc).append("\n</tool_call>")
          sb.append("<|im_end|>\n")
        case "tool" =>
          sb.append("<|im_start|>user\n<tool_response>\n").append(contentText(f, m)).append("\n</tool_response><|im_end|>\n")
        case role => // system (non-first) and anything else: ChatML role line
          sb.append("<|im_start|>").append(role).append("\n").append(contentText(f, m)).append("<|im_end|>\n")
    if o.addGenerationPrompt then sb.append(generationSuffix(f, o))
    sb.toString()

  private def isQwen3PostQuery(msgs: Seq[ChatMsg], m: ChatMsg): Boolean =
    val lastQ = msgs.lastIndexWhere(x => x.role == "user" && x.text != null && !x.scalar.startsWith("<tool_response>"))
    msgs.indexOf(m) > lastQ

  private def renderQwenOmni(msgs: Seq[ChatMsg], o: Options): String =
    val sb = new StringBuilder
    val (img, aud, vid) = placeholders(Family.QwenOmni)
    var rest = msgs
    if rest.headOption.exists(_.role != "system") then
      sb.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    var imgN = 0; var audN = 0; var vidN = 0
    for m <- rest do
      sb.append("<|im_start|>").append(m.role).append("\n")
      if m.hasParts then
        for p <- m.parts do p match
          case ImagePart(_) => imgN += 1; if o.addVisionId then sb.append(s"Picture $imgN: "); sb.append(img)
          case AudioPart(_) => audN += 1; if o.addAudioId then sb.append(s"Audio $audN: "); sb.append(aud)
          case VideoPart(_) => vidN += 1; if o.addVisionId then sb.append(s"Video $vidN: "); sb.append(vid)
          case TextPart(t) => sb.append(t)
      else sb.append(m.scalar)
      sb.append("<|im_end|>\n")
    if o.addGenerationPrompt then sb.append("<|im_start|>assistant\n")
    sb.toString()

  private val DS_BOS = "<｜begin▁of▁sentence｜>"
  private val DS_EOS = "<｜end▁of▁sentence｜>"

  private def renderDeepSeekV2(msgs: Seq[ChatMsg], o: Options): String =
    val sb = new StringBuilder(DS_BOS)
    for m <- msgs do m.role match
      case "user" => sb.append("User: ").append(contentText(Family.DeepSeekV2, m)).append("\n\n")
      case "assistant" => sb.append("Assistant: ").append(contentText(Family.DeepSeekV2, m)).append(DS_EOS)
      case "system" => sb.append(contentText(Family.DeepSeekV2, m)).append("\n\n")
      case _ =>
    if o.addGenerationPrompt then sb.append("Assistant:")
    sb.toString()

  private def renderDeepSeekV3(msgs: Seq[ChatMsg], o: Options): String =
    val sys = msgs.filter(_.role == "system").map(_.scalar).mkString("\n\n")
    val sb = new StringBuilder(DS_BOS).append(sys)
    for m <- msgs if m.role != "system" do m.role match
      case "user" => sb.append("<｜User｜>").append(contentText(Family.DeepSeekV3, m))
      case "assistant" =>
        if m.toolCalls.nonEmpty then
          sb.append("<｜Assistant｜><｜tool▁calls▁begin｜>")
          var first = true
          for tc <- m.toolCalls do
            if !first then sb.append("\n")
            sb.append("<｜tool▁call▁begin｜>function<｜tool▁sep｜>").append(tc).append("<｜tool▁call▁end｜>")
            first = false
          sb.append("<｜tool▁calls▁end｜>").append(DS_EOS)
        else sb.append("<｜Assistant｜>").append(contentText(Family.DeepSeekV3, m)).append(DS_EOS)
      case "tool" => sb.append("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>").append(contentText(Family.DeepSeekV3, m)).append("<｜tool▁output▁end｜><｜tool▁outputs▁end｜>")
      case _ =>
    if o.addGenerationPrompt then sb.append("<｜Assistant｜>")
    sb.toString()

  private def renderGlm4(msgs: Seq[ChatMsg], o: Options, v45: Boolean): String =
    val f = if v45 then Family.Glm45 else Family.Glm4
    val sb = new StringBuilder("[gMASK]")
    if v45 then // GLM-4.5 jinja: text after [gMASK] is whitespace-stripped by {%- --%}
      val lastUser = msgs.lastIndexWhere(_.role == "user")
      for (m, i) <- msgs.zipWithIndex do m.role match
        case "user" =>
          sb.append("<|user|>\n").append(contentText(f, m))
          if o.enableThinking.contains(false) && !contentText(f, m).endsWith("/nothink") then sb.append("/nothink")
        case "assistant" =>
          sb.append("<|assistant|>")
          val rc = Option(m.reasoningContent).getOrElse("")
          val body = contentText(f, m).trim
          if i > lastUser && rc.nonEmpty then sb.append("\n ").append(rc.trim).append(" ")
          else sb.append("\n ")
          if body.nonEmpty then sb.append("\n").append(body)
          for tc <- m.toolCalls do sb.append("\n<tool_call>").append(tc).append("\n</tool_call>")
          sb.append("\n")
        case "tool" => sb.append("<|observation|>\n<tool_response>\n").append(contentText(f, m)).append("\n</tool_response>")
        case "system" => sb.append("<|system|>\n").append(contentText(f, m))
        case _ =>
    else
      for m <- msgs do
        val body = contentText(f, m)
        if body.nonEmpty || m.hasParts then
          val tag = if m.role == "tool" then "observation" else m.role
          sb.append("<|").append(tag).append("|>\n").append(body)
    if o.addGenerationPrompt then sb.append(generationSuffix(f, o))
    sb.toString()

  private def renderKimi(msgs: Seq[ChatMsg], o: Options, vl: Boolean): String =
    val sb = new StringBuilder
    var rest = msgs
    if rest.headOption.exists(_.role != "system") then
      sb.append("<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>")
    for m <- rest do
      val head = m.role match
        case "system" => "<|im_system|>"
        case "assistant" => "<|im_assistant|>"
        case _ => "<|im_user|>"
      sb.append(head).append(m.role).append("<|im_middle|>")
      if vl && m.hasParts then
        val (img, aud, vid) = placeholders(Family.KimiVL)
        for p <- m.parts do p match
          case ImagePart(_) => sb.append(img)
          case AudioPart(_) => sb.append(aud)
          case VideoPart(_) => sb.append(vid)
          case TextPart(t) => sb.append(t)
      else sb.append(contentText(Family.Kimi, m))
      sb.append("<|im_end|>")
    if o.addGenerationPrompt then sb.append("<|im_assistant|>assistant<|im_middle|>")
    sb.toString()

  private def renderMiniMax(msgs: Seq[ChatMsg], o: Options): String =
    val sb = new StringBuilder
    for m <- msgs do m.role match
      case "system" => sb.append("<beginning_of_sentence>system ai_setting=assistant\n").append(contentText(Family.MiniMax, m)).append("<end_of_sentence>\n")
      case "user" => sb.append("<beginning_of_sentence>user name=user\n").append(contentText(Family.MiniMax, m)).append("<end_of_sentence>\n")
      case "assistant" =>
        sb.append("<beginning_of_sentence>ai name=assistant\n").append(contentText(Family.MiniMax, m)).append("<end_of_sentence>\n")
      case "tool" | "function" =>
        sb.append("<beginning_of_sentence>system function_response=functions\n{\"name\": \"").append(m.scalar).append("\", \"response\": ").append(contentText(Family.MiniMax, m)).append("}<end_of_sentence>\n")
      case _ =>
    if o.addGenerationPrompt then sb.append("<beginning_of_sentence>ai name=assistant\n")
    sb.toString()

  private def renderClaude(msgs: Seq[ChatMsg], o: Options): String =
    val sb = new StringBuilder
    var rest = msgs
    if rest.headOption.exists(_.role == "system") then
      sb.append(rest.head.scalar); rest = rest.tail
    var first = true
    for m <- rest do
      if !first || sb.nonEmpty then sb.append("\n\n")
      first = false
      m.role match
        case "assistant" => sb.append("Assistant: ").append(contentText(Family.Claude, m))
        case _ => sb.append("Human: ").append(contentText(Family.Claude, m))
    if o.addGenerationPrompt then sb.append("\n\nAssistant:")
    sb.toString()

  private def renderGemma(msgs: Seq[ChatMsg], o: Options): String =
    val sb = new StringBuilder
    for m <- msgs do
      val role = if m.role == "assistant" then "model" else m.role
      sb.append("<start_of_turn>").append(role).append("\n").append(contentText(Family.Gemma, m)).append("<end_of_turn>\n")
    if o.addGenerationPrompt then sb.append("<start_of_turn>model\n")
    sb.toString()

  private def renderGptOss(msgs: Seq[ChatMsg], o: Options): String =
    val sb = new StringBuilder
    sb.append("<|start|>system<|message|>").append(o.modelIdentity).append("\n")
      .append("Knowledge cutoff: 2024-06\n")
      .append("Current date: ").append(o.currentDate).append("\n\n")
      .append("Reasoning: ").append(o.reasoningEffort).append("\n\n")
      .append("# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>")
    var rest = msgs
    rest.headOption.filter(h => h.role == "system" || h.role == "developer").foreach { h =>
      sb.append("<|start|>developer<|message|># Instructions\n\n").append(h.scalar).append("\n\n<|end|>")
      rest = rest.tail
    }
    for m <- rest do m.role match
      case "assistant" =>
        val rc = Option(m.reasoningContent).getOrElse("")
        if rc.nonEmpty then sb.append("<|start|>assistant<|channel|>analysis<|message|>").append(rc).append("<|end|>")
        sb.append("<|start|>assistant<|channel|>final<|message|>").append(contentText(Family.GptOss, m)).append("<|end|>")
      case "tool" => sb.append("<|start|>assistant to=user<|channel|>commentary<|message|>").append(contentText(Family.GptOss, m)).append("<|end|>")
      case _ => sb.append("<|start|>user<|message|>").append(contentText(Family.GptOss, m)).append("<|end|>")
    if o.addGenerationPrompt then sb.append("<|start|>assistant\n")
    sb.toString()

  def render(f: Family, msgs: Seq[ChatMsg], o: Options = Options()): String = f match
    case Family.Qwen3 => renderChatML(f, msgs, o, vl = false, None)
    case Family.Qwen3VL => renderChatML(f, msgs, o, vl = true, None)
    case Family.MiMo => renderChatML(f, msgs, o, vl = false, Some("You are a helpful assistant."))
    case Family.MiMoVL => renderChatML(f, msgs, o, vl = true, Some("You are MiMo, an AI assistant developed by Xiaomi."))
    case Family.QwenOmni => renderQwenOmni(msgs, o)
    case Family.DeepSeekV2 => renderDeepSeekV2(msgs, o)
    case Family.DeepSeekV3 => renderDeepSeekV3(msgs, o)
    case Family.Glm4 => renderGlm4(msgs, o, v45 = false)
    case Family.Glm45 => renderGlm4(msgs, o, v45 = true)
    case Family.Kimi => renderKimi(msgs, o, vl = false)
    case Family.KimiVL => renderKimi(msgs, o, vl = true)
    case Family.MiniMax => renderMiniMax(msgs, o)
    case Family.Claude => renderClaude(msgs, o)
    case Family.Gemma => renderGemma(msgs, o)
    case Family.GptOss => renderGptOss(msgs, o)

  /** Single-turn convenience prompt (the old hand-spliced ChatML one-liner). */
  def promptForUser(f: Family, question: String, o: Options = Options()): String =
    render(f, userText(question), o)
  def promptForUserImage(f: Family, caption: String, o: Options = Options()): String =
    render(f, userWithImage(caption), o)
  def promptForUserAudio(f: Family, caption: String, o: Options = Options()): String =
    render(f, userWithAudio(caption), o)

  // ===================== detection by name / directory =====================

  private def normName(s: String): String =
    Option(s).getOrElse("").toLowerCase(java.util.Locale.ROOT).replaceAll("[^a-z0-9]", "")

  def familyForName(name: String): Family =
    val c = normName(name)
    if c.contains("gptoss") then return Family.GptOss
    if c.contains("minimax") then return Family.MiniMax
    if c.contains("mimo") then return if c.contains("vl") then Family.MiMoVL else Family.MiMo
    if c.contains("kimi") then return if c.contains("vl") then Family.KimiVL else Family.Kimi
    if c.contains("deepseek") then return if c.contains("v2") then Family.DeepSeekV2 else Family.DeepSeekV3
    if c.contains("glm") || c.contains("chatglm") then
      return if c.contains("45") || c.contains("moe") then Family.Glm45 else Family.Glm4
    if c.contains("claude") then return Family.Claude
    if c.contains("gemma") || c.contains("gemini") then return Family.Gemma
    if c.contains("omni") && c.contains("qwen") then return Family.QwenOmni
    if c.contains("qwen") && (c.contains("vl") || c.contains("vision")) then return Family.Qwen3VL
    Family.Qwen3 // includes qwen3/qwen4/qwen2.5(ChatML) textual families

  private def readTextOr(p: Path, dflt: String): String =
    try if Files.isRegularFile(p) then new String(Files.readAllBytes(p), StandardCharsets.UTF_8) else dflt
    catch case _: Throwable => dflt

  private def tokStr(tc: JSONObject, k: String): String =
    if tc == null || !tc.has(k) || tc.isNull(k) then ""
    else tc.get(k) match
      case o: JSONObject => o.optString("content", "")
      case v => String.valueOf(v)

  /** Detect family from a checkpoint dir: tokenizer special tokens first
    * (they are unambiguous), then model_type/architecture/name. */
  def detect(dir: Path): Family =
    if dir == null then return Family.Qwen3
    var tc: JSONObject = null
    try tc = new JSONObject(readTextOr(dir.resolve("tokenizer_config.json"), "{}")) catch case _: Throwable => ()
    val tmplKey = if tc != null && tc.has("chat_template") && !tc.isNull("chat_template") then String.valueOf(tc.get("chat_template")) else ""
    val tmplFile = readTextOr(dir.resolve("chat_template.jinja"), "") + readTextOr(dir.resolve("chat_template.json"), "")
    val tmpl = tmplKey + tmplFile
    val added = if tc != null && tc.has("added_tokens_decoder") && !tc.isNull("added_tokens_decoder") then tc.getJSONObject("added_tokens_decoder").toString else ""
    val all = (added + tmpl).toLowerCase(java.util.Locale.ROOT)
    val dirName = Option(dir.getFileName).map(_.toString).getOrElse("")
    // unambiguous token signatures
    if all.contains("<|channel|>") || all.contains("harmony") then return Family.GptOss
    if all.contains("<|media_pad|>") then return Family.KimiVL
    if all.contains("<|im_user|>") then return Family.Kimi
    if all.contains("<|AUDIO|>") || all.contains("audio_bos") then return Family.QwenOmni
    if tmpl.contains("ai_setting=assistant") || tmpl.contains("beginning_of_sentence") && tmpl.contains("name=assistant") then return Family.MiniMax
    if all.contains("/nothink") then return Family.Glm45
    if all.contains("[gMASK]") then return Family.Glm4
    if all.contains("begin▁of▁sentence") || all.contains("<｜user｜>") then
      return if tmpl.contains("<｜User｜>") || tmpl.contains("tool▁calls") then Family.DeepSeekV3 else Family.DeepSeekV2
    if all.contains("<start_of_turn>") then return Family.Gemma
    if tmpl.contains("<|vision_start|><|image_pad|>") || tmpl.contains("<|vision_start|><|video_pad|>") then
      return if normName(dirName).contains("mimo") || tmpl.contains("You are MiMo") then Family.MiMoVL else Family.Qwen3VL
    if tmpl.contains("<|IMAGE|>") || tmpl.contains("<|AUDIO|>") then return Family.QwenOmni
    // config / name fallback
    var modelType = ""
    var arch = ""
    try
      val cfg = new JSONObject(readTextOr(dir.resolve("config.json"), "{}"))
      modelType = cfg.optString("model_type", "")
      val a = cfg.optJSONArray("architectures")
      if a != null && a.length() > 0 then arch = a.optString(0, "")
    catch case _: Throwable => ()
    val byName = familyForName(List(dirName, modelType, arch).mkString(" "))
    // GLM-4-MoE architectures carry "Glm4Moe" -> familyForName maps moe->Glm45 already.
    byName

  def tokensOf(f: Family): (String, String, String) = f match // (bos, pad, eos) common values
    case Family.DeepSeekV2 | Family.DeepSeekV3 => (DS_BOS, DS_EOS, DS_EOS)
    case Family.Kimi | Family.KimiVL => ("[BOS]", "[PAD]", "[EOS]")
    case Family.MiniMax => ("<beginning_of_sentence>", "<end_of_document>", "<end_of_sentence>")
    case Family.Glm4 | Family.Glm45 => ("", "<|endoftext|>", "<|endoftext|>")
    case Family.GptOss => ("", "<|endoftext|>", "<|return|>")
    case Family.Gemma => ("<bos>", "<pad>", "<eos>")
    case _ => ("", "<|endoftext|>", "<|im_end|>")

  def renderForDir(dir: Path, msgs: Seq[ChatMsg], o: Options = Options()): String =
    render(detect(dir), msgs, o)
  def promptForUser(dir: Path, question: String): String = promptForUser(dir, question, Options())
  def promptForUserImage(dir: Path, caption: String): String = promptForUserImage(dir, caption, Options())
  def promptForUserAudio(dir: Path, caption: String): String = renderForDir(dir, userWithAudio(caption), Options())
  def promptForUser(dir: Path, question: String, o: Options): String =
    renderForDir(dir, userText(question), o)
  def promptForUserImage(dir: Path, caption: String, o: Options): String =
    renderForDir(dir, userWithImage(caption), o)

  /** Built-in family names (aliases accepted by [[familyForName]]). */
  val families: List[String] = List(
    "qwen3", "qwen4", "qwen3vl", "qwen-omni", "deepseekv2", "deepseekv3",
    "glm4", "glm4moe", "glm45", "kimi", "kimi-vl", "minimax", "mimo", "mimo-vl",
    "claude", "gemini", "gemma", "gpt-oss", "gpt")

  def familyForAlias(alias: String): Family =
    val c = normName(alias)
    if c == "qwen4" then Family.Qwen3
    else if c == "gpt" then Family.GptOss
    else if c == "gemini" then Family.Gemma
    else if c == "glm4moe" then Family.Glm45
    else familyForName(alias)

  // ============================ verify main ============================
  // Prints one `CASE|family|label|rendered(escaped)` line per case so an
  // external checker (python + official Jinja) can diff byte-for-byte.
  @main def templateVerifyMain(args: String*): Unit =
    def esc(s: String): String = s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")
    val sysU = Seq(ChatMsg("system", text = "You are helpful."), ChatMsg("user", text = "你好，请介绍自己。"))
    val multi = Seq(ChatMsg("user", text = "你好"), ChatMsg("assistant", text = "你好！有什么可以帮你？"), ChatMsg("user", text = "谢谢"))
    val userOnly = userText("你好，请介绍自己。")
    val img = userWithImage("请描述这张图片。")
    val aud = userWithAudio("请转写这段音频。")
    val fams = List(Family.Qwen3, Family.Qwen3VL, Family.QwenOmni, Family.DeepSeekV2, Family.DeepSeekV3,
      Family.Glm4, Family.Glm45, Family.Kimi, Family.KimiVL, Family.MiniMax, Family.MiMo, Family.MiMoVL,
      Family.Claude, Family.Gemma, Family.GptOss)
    for f <- fams do
      println(s"CASE|$f|sysuser|${esc(render(f, sysU))}")
      println(s"CASE|$f|multi|${esc(render(f, multi))}")
      println(s"CASE|$f|useronly|${esc(render(f, userOnly))}")
    println(s"CASE|Qwen3VL|image|${esc(render(Family.Qwen3VL, img))}")
    println(s"CASE|QwenOmni|imageaudio|${esc(render(Family.QwenOmni, userWithParts(ImagePart(), AudioPart(), TextPart("描述媒体内容。"))))}")
    println(s"CASE|KimiVL|image|${esc(render(Family.KimiVL, img))}")
    println(s"CASE|GLM45|nothink|${esc(render(Family.Glm45, userOnly, Options(enableThinking = Some(false))))}")
    println(s"CASE|Qwen3|nothink|${esc(render(Family.Qwen3, userOnly, Options(enableThinking = Some(false))))}")
    println(s"CASE|detect|qwen3vl|${detect(Path.of("/home/muller/models/Qwen3-VL-2B-Instruct"))}")
    println(s"CASE|detect|qwen3|${detect(Path.of("/home/muller/models/Qwen3-0.6B"))}")
    println(s"CASE|aliases|${familyForName("zai-org/GLM-4.5")},${familyForName("XiaomiMiMo/MiMo-VL-7B-RL")},${familyForAlias("qwen4")},${familyForAlias("gemini")},${familyForAlias("gpt")}")
