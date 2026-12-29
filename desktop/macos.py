"""Receive Finder/DAW document events on pywebview's existing Cocoa delegate."""


def install(documents):
    import AppKit
    from webview.platforms.cocoa import BrowserView

    class QuillDocumentDelegate(BrowserView.AppDelegate):
        def application_openFiles_(self, application, paths):
            for path in paths:
                documents.add(str(path))
            application.replyToOpenOrPrint_(AppKit.NSApplicationDelegateReplySuccess)

        def application_openURLs_(self, application, urls):
            for url in urls:
                if url.isFileURL():
                    documents.add(str(url.path()))

        def application_openFile_(self, application, path):
            documents.add(str(path))
            return True

    delegate = QuillDocumentDelegate.alloc().init()
    BrowserView._shared_app_delegate = delegate
    BrowserView.app.setDelegate_(delegate)
