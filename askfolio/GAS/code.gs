function doGet() {
  return HtmlService.createHtmlOutputFromFile('index')
    .setTitle('AskFolio — AI 인터랙티브 포트폴리오')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}

function doPost(e) {
  try {
    var body = JSON.parse(e.postData.contents || '{}');
    var serviceUrl = (body.serviceUrl || '').trim().replace(/\/+$/, '');
    if (!serviceUrl) {
      return ContentService.createTextOutput(
        JSON.stringify({ status: 'error', message: 'serviceUrl is required' })
      ).setMimeType(ContentService.MimeType.JSON);
    }

    var props = PropertiesService.getScriptProperties();
    props.setProperty('PYTHON_SERVER_URL', serviceUrl);
    props.setProperty('SERVICE_URL', serviceUrl);
    if (body.serviceName) {
      props.setProperty('SERVICE_NAME', String(body.serviceName));
    }

    return ContentService.createTextOutput(
      JSON.stringify({ status: 'ok', serviceUrl: serviceUrl })
    ).setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(
      JSON.stringify({ status: 'error', message: String(err) })
    ).setMimeType(ContentService.MimeType.JSON);
  }
}

function getPythonServerUrl_() {
  var props = PropertiesService.getScriptProperties();
  var url = props.getProperty('PYTHON_SERVER_URL') || props.getProperty('SERVICE_URL') || '';
  return url.trim().replace(/\/+$/, '');
}

function callPythonApi_(path, method, payload, extraHeaders) {
  var baseUrl = getPythonServerUrl_();
  if (!baseUrl) {
    return { ok: false, status: 0, error: 'PYTHON_SERVER_URL 스크립트 속성이 설정되지 않았습니다.' };
  }

  var options = {
    method: method || 'get',
    contentType: 'application/json',
    muteHttpExceptions: true,
    headers: extraHeaders || {},
  };
  if (payload !== undefined && payload !== null) {
    options.payload = JSON.stringify(payload);
  }

  try {
    var response = UrlFetchApp.fetch(baseUrl + path, options);
    var code = response.getResponseCode();
    var text = response.getContentText();
    var parsed = {};
    try { parsed = JSON.parse(text || '{}'); } catch (e) { parsed = { raw: text }; }
    if (code >= 200 && code < 300) {
      return { ok: true, status: code, data: parsed };
    }
    return { ok: false, status: code, error: parsed.detail || parsed.error || ('서버 오류 (' + code + ')'), data: parsed };
  } catch (err) {
    return { ok: false, status: 0, error: '네트워크 연결 오류: ' + String(err) };
  }
}

function checkServerHealth() {
  var res = callPythonApi_('/health', 'get');
  if (res.ok) {
    return { connected: true, serverUrlConfigured: true, health: res.data };
  }
  return { connected: false, serverUrlConfigured: Boolean(getPythonServerUrl_()), error: res.error };
}

function fetchPortfolio() { return callPythonApi_('/api/portfolio', 'get'); }
function askAiChat(message, history) { return callPythonApi_('/api/chat', 'post', { message: message, history: history || [] }); }
function submitContact(payload) { return callPythonApi_('/api/contact', 'post', payload); }
function fetchAdminOverview() {
  var email = Session.getActiveUser().getEmail() || '';
  return callPythonApi_('/api/admin/overview', 'get', null, { 'X-Admin-Email': email });
}
function createAdminProject(payload) {
  var email = Session.getActiveUser().getEmail() || '';
  return callPythonApi_('/api/admin/projects', 'post', payload, { 'X-Admin-Email': email });
}
