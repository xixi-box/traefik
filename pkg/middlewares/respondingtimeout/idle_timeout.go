package respondingtimeout

import (
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// wrapIdle bounds each read of the request body by readIdle, and each write of the response by writeIdle,
// as client_body_timeout and send_timeout do in NGINX: the time between two successive operations, not the
// whole request. Zero leaves that side alone. It returns next when both are zero.
//
// A deadline is armed only while a read or a write waits, and cleared when it returns. Over HTTP/2 a deadline
// is a timer of the stream, which resets the stream when it fires, even when nothing waits: a deadline left
// armed between two operations would cut a stream that is only quiet.
//
// When a read of the body waits longer than readIdle and the handler returns without writing a response, the
// client gets 408 Request Timeout, as with client_body_timeout in NGINX. A handler may swallow the read error and
// return (the Coraza middleware does), and net/http would then send an empty 200 OK. When the handler answers the
// timed-out read with an error of 500 or more (the proxy answers 504 Gateway Timeout), the client gets 408 in its
// place. A response that the handler has started is left as it is. A write that waits longer than writeIdle needs
// no such answer: the response has started, and the connection or the stream is closed with the error.
//
// Requests that switch protocols (WebSocket, ...) and CONNECT requests are left alone: the handler hijacks the
// connection, and the hijacked connection has no deadline.
func wrapIdle(next http.Handler, readIdle, writeIdle time.Duration) http.Handler {
	if readIdle <= 0 && writeIdle <= 0 {
		return next
	}

	return &idleHandler{next: next, readIdle: readIdle, writeIdle: writeIdle}
}

type idleHandler struct {
	next      http.Handler
	readIdle  time.Duration
	writeIdle time.Duration
}

func (h *idleHandler) ServeHTTP(rw http.ResponseWriter, req *http.Request) {
	if req.Method == http.MethodConnect || isUpgradeRequest(req) {
		h.next.ServeHTTP(rw, req)
		return
	}

	state := &idleState{responseController: http.NewResponseController(rw)}
	defer state.release(req, h.writeIdle)

	if h.readIdle > 0 && req.Body != nil && req.Body != http.NoBody {
		req.Body = &idleBody{ReadCloser: req.Body, state: state, timeout: h.readIdle}
	}

	w := &idleWriter{ResponseWriter: rw, state: state, timeout: h.writeIdle, req: req}

	h.next.ServeHTTP(w, req)

	if state.readTimedOut.Load() && !w.wrote.Load() {
		requestTimeout(w, req)
	}
}

// idleState guards the response controller: the proxy may still read the body from its own goroutine after
// the handler has returned, when the ResponseWriter must not be used anymore (it panics over HTTP/2).
type idleState struct {
	responseController *http.ResponseController

	mu       sync.Mutex
	released bool

	// readTimedOut is set when a read of the body waited longer than the idle timeout.
	readTimedOut atomic.Bool
}

func (s *idleState) setReadDeadline(t time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if !s.released {
		_ = s.responseController.SetReadDeadline(t)
	}
}

func (s *idleState) setWriteDeadline(t time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if !s.released {
		_ = s.responseController.SetWriteDeadline(t)
	}
}

// release ends the use of the response controller when the handler returns.
// net/http writes what is still buffered after the handler returns. Over HTTP/1 a deadline armed here bounds that
// last write, and net/http clears the write deadline once the response is finished (conn.serve, after
// finishRequest), so it is not left for the next request on the connection. Over HTTP/2 the deadline is cleared:
// left armed, it would reset the stream.
func (s *idleState) release(req *http.Request, writeIdle time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.released {
		return
	}
	s.released = true

	if writeIdle <= 0 {
		return
	}

	if req.ProtoMajor == 1 {
		_ = s.responseController.SetWriteDeadline(time.Now().Add(writeIdle))
		return
	}

	_ = s.responseController.SetWriteDeadline(time.Time{})
}

type idleBody struct {
	io.ReadCloser

	state   *idleState
	timeout time.Duration
}

func (b *idleBody) Read(p []byte) (int, error) {
	b.state.setReadDeadline(time.Now().Add(b.timeout))
	n, err := b.ReadCloser.Read(p)
	b.state.setReadDeadline(time.Time{})

	if err != nil && isTimeout(err) {
		b.state.readTimedOut.Store(true)
	}

	return n, err
}

// isTimeout reports whether err is a read deadline that fired: os.ErrDeadlineExceeded over HTTP/2, a timeout
// net.Error over HTTP/1.
func isTimeout(err error) bool {
	if errors.Is(err, os.ErrDeadlineExceeded) {
		return true
	}

	var netErr net.Error

	return errors.As(err, &netErr) && netErr.Timeout()
}

// idleWriter bounds each write of the response by timeout, when it is not zero, and records whether the handler
// started a response.
type idleWriter struct {
	http.ResponseWriter

	state   *idleState
	timeout time.Duration
	req     *http.Request

	// wrote is set once the handler has written a final status, a body byte or a flush.
	wrote atomic.Bool

	// replaced is set when the error status of the handler was replaced by 408 Request Timeout; the body of that
	// error is then dropped. Only the goroutine of the handler uses it.
	replaced bool
}

// WriteHeader replaces the error status of the proxy by 408 Request Timeout when a read of the body timed out
// before the response started. The proxy cannot forward a body that stopped, so it ends the request with an error
// of its own: 504 Gateway Timeout for the read deadline, 502 Bad Gateway for another error that follows it
// (pkg/proxy/httputil ComputeStatusCode). The cause is the client, and NGINX answers 408 when
// client_body_timeout fires. Only a status of 500 or more is replaced: a handler that answers the read error
// with a 4xx of its own keeps it.
func (w *idleWriter) WriteHeader(code int) {
	// An informational status (100 Continue, 103 Early Hints, ...) does not start the response.
	if code < http.StatusOK {
		w.ResponseWriter.WriteHeader(code)
		return
	}

	if !w.wrote.Swap(true) && code >= http.StatusInternalServerError && w.state.readTimedOut.Load() {
		w.replaced = true
		requestTimeout(w.ResponseWriter, w.req)

		return
	}

	w.ResponseWriter.WriteHeader(code)
}

func (w *idleWriter) Write(p []byte) (int, error) {
	if w.replaced {
		return len(p), nil
	}

	w.wrote.Store(true)

	w.arm()
	n, err := w.ResponseWriter.Write(p)
	w.disarm()

	return n, err
}

// FlushError is preferred over Flush by http.ResponseController.
func (w *idleWriter) FlushError() error {
	w.wrote.Store(true)

	w.arm()
	err := w.state.responseController.Flush()
	w.disarm()

	return err
}

func (w *idleWriter) Flush() {
	_ = w.FlushError()
}

func (w *idleWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func (w *idleWriter) arm() {
	if w.timeout > 0 {
		w.state.setWriteDeadline(time.Now().Add(w.timeout))
	}
}

func (w *idleWriter) disarm() {
	if w.timeout > 0 {
		w.state.setWriteDeadline(time.Time{})
	}
}

// requestTimeout answers 408 Request Timeout on rw, as NGINX does when client_body_timeout fires. The body was not
// read to its end, so over HTTP/1 the connection is closed after the answer. Over HTTP/2 only the stream ends: a
// Connection header there would close the whole connection, with its other streams.
func requestTimeout(rw http.ResponseWriter, req *http.Request) {
	if req.ProtoMajor == 1 {
		rw.Header().Set("Connection", "close")
	}

	http.Error(rw, http.StatusText(http.StatusRequestTimeout), http.StatusRequestTimeout)
}
